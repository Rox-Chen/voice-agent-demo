"""Create repeatable Mandarin test audio. These fixtures are synthesized."""

import asyncio
import json
import sys
import wave
from pathlib import Path

import numpy as np

from voice_demo.reply import synthesize


async def phrase(text, voice, level):
    rate, pcm = await synthesize(text, voice)
    source = np.frombuffer(pcm, "<i2").astype(np.float32) / 32768
    mono = np.interp(np.arange(round(len(source) * 16000 / rate)) * rate / 16000,
                     np.arange(len(source)), source)
    active = mono[np.abs(mono) > .005]
    if len(active):
        mono *= level / np.sqrt(np.mean(active * active))
    return mono


def write(folder, name, signal):
    with wave.open(str(folder / name), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes((np.clip(signal, -1, 1) * 32767).astype("<i2").tobytes())


async def make_challenges(folder):
    folder.mkdir(parents=True, exist_ok=True)
    cases = (
        ("meeting-400", "帮我订一个会议", "时间改到周五下午", .40),
        ("meeting-600", "帮我订一个会议", "时间改到周五下午", .60),
        ("weather-400", "查一下上海明天的天气", "顺便告诉我星期五会不会下雨", .40),
        ("weather-600", "查一下上海明天的天气", "顺便告诉我星期五会不会下雨", .60),
        ("unfinished-500", "我想知道怎么", "把照片发给我的朋友", .50),
    )
    clips, labels = {}, {}
    for name, prefix, suffix, gap in cases:
        for text in (prefix, suffix):
            if text in clips:
                continue
            clip = await phrase(text, "Tingting", .07)
            active = np.flatnonzero(np.abs(clip) > .004)
            if not active.size:
                raise ValueError("TTS 没有生成可用的中文测试语音。")
            clips[text] = clip[max(0, active[0] - 96):active[-1] + 97]
        speech = np.concatenate((np.zeros(6400), clips[prefix], np.zeros(round(gap * 16000)),
                                 clips[suffix]))
        write(folder, name + ".wav", np.concatenate((speech, np.zeros(42000))))
        labels[name] = dict(tail_s=len(speech) / 16000, prefix=prefix, suffix=suffix, gap_s=gap)
    (folder / "labels.json").write_text(json.dumps(labels, ensure_ascii=False, indent=2) + "\n")


async def main(folder):
    folder.mkdir(parents=True, exist_ok=True)
    a = await phrase("如果明天下雨的话", "Tingting", .086)
    b = await phrase("帮我想一个室内活动", "Tingting", .086)
    bg = await phrase("我们昨天买了面包，你等一下顺路去拿一瓶牛奶，别忘了付停车费。", "Rocko (Chinese (China mainland))", .006)
    short = np.zeros(8000)
    end = np.zeros(40000)
    foreground = np.concatenate((short, a, np.zeros(11400), b, end))
    background = np.resize(bg, foreground.size)
    noise = np.random.default_rng(42).normal(0, .0015, foreground.size)
    write(folder, "clean.wav", foreground)
    write(folder, "mixed.wav", foreground + background + noise)
    write(folder, "background.wav", background + noise)
    await make_challenges(folder / "challenges")


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/synthetic")))
