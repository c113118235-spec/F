import os
import sys
import uvicorn
from fastapi import FastAPI, WebSocket
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import LLMRunFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.openai.stt import OpenAISTTService
from pipecat.services.openai.tts import OpenAITTSService
from pipecat.transports.websocket.fastapi import (
    FastAPIWebsocketParams,
    FastAPIWebsocketTransport,
)

# 根據 PDF 文件設定的基本資訊 
API_KEY = "QzExMzExODIzNToxNzc5NDMzNzk5OjcwY2QzOWNjMDAxNDY3ZWIwNTdiYTM1NTBkNWQzMDM0ZDJkYzU5NWM1YTdiODU3Mjg1YWJmYmY2OWQ2MjgzMGQ="
BASE_URL = "https://b225.54ucl.com/capystar/v1"

logger.remove()
logger.add(sys.stderr, level="DEBUG")

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

@app.get("/")
async def get_index():
    return FileResponse("index.html")

async def run_bot(websocket: WebSocket):
    transport = FastAPIWebsocketTransport(
        websocket=websocket,
        params=FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            add_wav_header=True,
            vad_enabled=True,
            vad_analyzer=SileroVADAnalyzer(),
        )
    )

    # 1. ASR 語音轉文字 
    stt = OpenAISTTService(
        api_key=API_KEY,
        base_url=BASE_URL,
        settings=OpenAISTTService.Settings(model="qwen3-asr-1.7b")
    )

    # 2. TTS 文字轉語音 
    tts = OpenAITTSService(
        api_key=API_KEY,
        base_url=BASE_URL, 
        settings=OpenAITTSService.Settings(
            model="fish-speech-server",
            # 注意：文件沒寫 voice 範例，暫時保留 alloy 或嘗試留空
            voice="alloy" 
        )
    )

    # 3. LLM 對話模型 (使用文件中列出的模型) [cite: 4]
    llm = OpenAILLMService(
        api_key=API_KEY,
        base_url=BASE_URL,
        settings=OpenAILLMService.Settings(model="nemotron-3-super-120b")
    )

    context = LLMContext()
    context.add_message({"role": "system", "content": "你是一位專業的台灣助教。請絕對使用繁體中文回答。"})

    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(),
    )

    # 調整順序：讓文字(Transport Output)先於 TTS，避免 404 報錯卡死對話 
    pipeline = Pipeline([
        transport.input(),
        stt,
        user_aggregator,
        llm,
        transport.output(),
        tts,
        assistant_aggregator,
    ])

    task = PipelineTask(pipeline, params=PipelineParams(audio_out_sample_rate=24000))

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info("🎉 連線成功，使用 AI 商店模型規格。")
        await task.queue_frames([LLMRunFrame()])

    runner = PipelineRunner(handle_sigint=False)
    await runner.run(task)

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    await run_bot(websocket)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8765)