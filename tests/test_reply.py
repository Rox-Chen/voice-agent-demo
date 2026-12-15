import asyncio
import os
import shlex
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from voice_demo.reply import CLARIFY, NativeSpeech, Reply


class NativeSpeechTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.marker = Path(folder.name) / "waiting"
        self.fail_flag = Path(folder.name) / "fail"
        source = f"""
import json, os, sys, time
from pathlib import Path
for line in sys.stdin:
    request = json.loads(line)
    if request["text"] == "wait":
        Path({str(self.marker)!r}).touch()
        time.sleep(30)
    elif request["text"] == "oversized":
        sys.stdout.write("x" * 200_000)
        sys.stdout.flush()
    elif Path({str(self.fail_flag)!r}).exists():
        sys.exit(1)
    else:
        Path(request["path"]).write_bytes(str(os.getpid()).encode())
        print(json.dumps({{"ok": True}}), flush=True)
"""
        self.executable = Path(folder.name) / "worker"
        self.executable.write_text("#!/bin/sh\nexec " + shlex.quote(sys.executable)
                                   + " -u -c " + shlex.quote(source) + "\n")
        self.executable.chmod(0o700)

    async def convert(self, source, destination):
        return 24000, source.read_bytes()

    async def test_worker_is_reused_and_restarted_after_cancellation(self):
        native = NativeSpeech(self.executable)
        self.addAsyncCleanup(native.close)
        with patch("voice_demo.reply._convert_pcm", side_effect=self.convert):
            _, first_pid = await native.synthesize("one", "Tingting")
            _, second_pid = await native.synthesize("two", "Tingting")
            self.assertEqual(first_pid, second_pid)
            pending = asyncio.create_task(native.synthesize("wait", "Tingting"))
            async with asyncio.timeout(2):
                while not self.marker.exists():
                    await asyncio.sleep(.01)
            pending.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await pending
            _, new_pid = await native.synthesize("three", "Tingting")
            self.assertNotEqual(first_pid, new_pid)
            with self.assertRaises(ProcessLookupError):
                os.kill(int(first_pid), 0)

    async def test_failed_worker_falls_back_to_existing_synthesis(self):
        native = NativeSpeech(self.executable)
        with patch("voice_demo.reply.shutil.which", return_value="/usr/bin/say"):
            reply = Reply(echo=True, native=native)
        self.addAsyncCleanup(native.close)
        self.fail_flag.touch()
        with patch("voice_demo.reply.synthesize", new_callable=AsyncMock) as fallback:
            fallback.return_value = (24000, b"fallback")
            self.assertEqual(await reply([]), (CLARIFY, 24000, b"fallback"))
            self.fail_flag.unlink()
            self.assertEqual(await reply([]), (CLARIFY, 24000, b"fallback"))
            self.assertEqual(fallback.await_count, 2)
            fallback.assert_awaited_with(CLARIFY, "Tingting")

    async def test_oversized_worker_response_is_reaped_before_retry(self):
        native = NativeSpeech(self.executable)
        self.addAsyncCleanup(native.close)
        with patch("voice_demo.reply._convert_pcm", side_effect=self.convert):
            with self.assertRaises(ValueError):
                await native.synthesize("oversized", "Tingting")
            rate, pcm = await native.synthesize("next", "Tingting")
        self.assertEqual(rate, 24000)
        self.assertTrue(pcm.isdigit())
