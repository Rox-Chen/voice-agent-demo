const start = document.querySelector("#start");
const end = document.querySelector("#end");
const stopReply = document.querySelector("#stop-reply");
const skipPvad = document.querySelector("#skip-pvad");
const manualTurn = document.querySelector("#manual-turn");
const manualDiscard = document.querySelector("#manual-discard");
const status = document.querySelector("#status");
const inputStatus = document.querySelector("#input-status");
const meter = document.querySelector("#level");
const inputIndicator = document.querySelector("#input");
const recordingIndicator = document.querySelector("#recording");
const callOptions = document.querySelector("#call-options");
const pvadHelp = document.querySelector("#pvad-help");
const transcript = document.querySelector("#transcript");
const heard = document.querySelector("#heard");
const reply = document.querySelector("#reply");
const runtimeVersion = document.querySelector("#runtime-version");
const connectionState = document.querySelector("#connection-state");
const connectLatency = document.querySelector("#latency-connect");
const firstAudioLatency = document.querySelector("#latency-first-audio");
const eventLog = document.querySelector("#event-log");
const settingsForm = document.querySelector("#audio-settings");
const settingsFields = document.querySelector("#audio-fields");
const options = settingsForm.elements;
let active = null;
let capabilitiesLoaded = false;
let hasPvad = false;

function setConnectionState(value) {
  if (connectionState) connectionState.textContent = value;
}

function formatDuration(value) {
  return `${Math.max(0, Math.round(value))} ms`;
}

function recordEvent(call, type, details = "") {
  if (!eventLog || !call) return;
  const elapsed = Math.max(0, Math.round(performance.now() - call.startedAt));
  call.events ??= [];
  call.events.push(`+${elapsed} ms  ${type}${details ? ` · ${details}` : ""}`);
  call.events = call.events.slice(-8);
  eventLog.textContent = call.events.join("\n");
}

function recordFirstAudio(call, replyId, bytes) {
  if (!Number.isFinite(call.replyStartedAt) || replyId !== call.replyId || call.firstAudioReplyId === replyId) return;
  const latency = performance.now() - call.replyStartedAt;
  call.firstAudioReplyId = replyId;
  if (firstAudioLatency) firstAudioLatency.textContent = formatDuration(latency);
  recordEvent(call, "audio_pcm", `${bytes} B · 首包 ${formatDuration(latency)}`);
}

let automaticProfile = null;
function syncSettings() {
  const segmented = options.mode?.value === "segments" || segmentsRequested;
  if (segmented) {
    automaticProfile ??= options.profile.value;
    options.profile.value = "fusion";
  } else if (automaticProfile !== null) {
    options.profile.value = automaticProfile;
    automaticProfile = null;
  }
  options.profile.disabled = segmented || skimRequested;
  const fusion = options.profile.value === "fusion" && !segmented;
  options.min_pause_ms.disabled = !fusion;
  options.confirmation_ms.disabled = !fusion;
  options.confirmation_ms.min = options.min_pause_ms.value;
  const noEnrollment = segmented || options.profile.value === "focus";
  if (noEnrollment) options.pvad.value = "0";
  options.pvad.disabled = !hasPvad || noEnrollment;
  const personalized = !options.pvad.disabled && options.pvad.value === "1";
  options.pvad_threshold.disabled = !personalized;
  options.pvad_hold_ms.disabled = !personalized;
}

const requested = new URLSearchParams(location.search);
const skimRequested = requested.get("skim") === "1";
const segmentsRequested = requested.get("segments") === "1";

fetch("/settings").then(async response => {
  if (!response.ok) throw new Error("音频设置读取失败");
  const {defaults, semantic, rnnoise, voice_interrupt, pvad, skim, segments, version} = await response.json();
  hasPvad = pvad;
  if (runtimeVersion) runtimeVersion.textContent = version || "未知版本";
  if (skimRequested && (!skim || !semantic)) {
    status.textContent = "本机 SkiM 试用暂不可用。";
    return;
  }
  if (segmentsRequested && (!segments || skimRequested)) {
    status.textContent = "本机主动分句试用不可用，或与 SkiM 试用冲突。";
    return;
  }
  options.profile.querySelector('[value="fusion"]').disabled = !semantic;
  options.denoise.querySelector('[value="rnnoise"]').disabled = !rnnoise;
  options.voice_interrupt.disabled = !voice_interrupt;
  if (options.mode) options.mode.disabled = !segments || segmentsRequested || skimRequested;
  if (!pvad) pvadHelp.textContent = "本机 pVAD 模型未加载。";
  for (const [key, value] of Object.entries(defaults)) {
    if (!options[key]) continue;
    if (key === "profile" && !Array.from(options.profile.options).some(option => option.value === value)) {
      options.profile.add(new Option(value, value));
    }
    options[key].value = typeof value === "boolean" ? String(Number(value)) : value;
  }
  if (skimRequested || segmentsRequested) {
    if (options.mode && segmentsRequested) options.mode.value = "segments";
    options.profile.value = "fusion";
    if (skimRequested) options.denoise.value = "off";
    options.pvad.value = "0";
    options.profile.disabled = skimRequested;
    options.denoise.disabled = skimRequested;
    status.textContent = segmentsRequested
      ? "主动分句试用 · 请先播放持续背景，再开口"
      : "SkiM 无声纹试用 · 可以开始通话";
  } else {
    status.textContent = "未通话 · 参数已就绪";
  }
  capabilitiesLoaded = true;
  settingsFields.disabled = active !== null;
  start.disabled = active !== null;
  syncSettings();
}).catch(() => { status.textContent = "音频设置读取失败，请刷新页面重试。"; });
settingsForm.addEventListener("submit", event => event.preventDefault());
settingsForm.addEventListener("input", syncSettings);

function stopPlayback(call) {
  if (call.speechStream) {
    for (const source of call.speechStream.sources) {
      source.onended = null;
      source.stop();
      source.disconnect();
    }
    call.speechStream.bus?.disconnect();
    call.speechStream = null;
  }
  if (call.source) {
    call.source.onended = null;
    call.source.stop();
    call.source.disconnect();
    call.source = null;
  }
  if (call.playbackProbe) {
    call.playbackProbe.port.close();
    call.playbackProbe.disconnect();
    call.playbackProbe = null;
  }
}

function setStopReplyVisible(visible) {
  if (stopReply) stopReply.hidden = !visible;
}

function setManualTurnState(call, state = "idle") {
  call.manualTurnState = state;
  manualTurn.hidden = !call.manualTurn;
  manualTurn.disabled = Number.isSafeInteger(call.replyId) || state === "finalizing" || state === "waiting";
  manualTurn.textContent = {recording: "检查转写", review: "确认发送"}[state] ?? "开始手动说话";
  manualDiscard.hidden = !call.manualTurn || state !== "review";
}

function toggleManualTurn(discard = false) {
  const call = active;
  if (!call?.manualTurn || manualTurn.disabled || call.socket.readyState !== WebSocket.OPEN) return;
  const state = call.manualTurnState;
  const event = state === "review"
    ? {type: discard ? "manual_turn_discard" : "manual_turn_confirm", review_id: call.manualReviewId}
    : {type: state === "recording" ? "manual_turn_submit" : "manual_turn_start"};
  setManualTurnState(call, "waiting");
  call.socket.send(JSON.stringify(event));
}

function hangup(message = "未通话") {
  const call = active;
  active = null;
  if (call) {
    clearInterval(call.inputWatch);
    clearTimeout(call.enrollmentTimer);
    call.stream?.getTracks().forEach(track => track.stop());
    stopPlayback(call);
    call.context.close().catch(() => {});
    if (call.socket?.readyState === WebSocket.OPEN) {
      call.socket.send(JSON.stringify({type: "hangup"}));
    }
    call.socket?.close();
  }
  inputIndicator.hidden = true;
  skipPvad.hidden = true;
  manualTurn.hidden = true;
  manualDiscard.hidden = true;
  recordingIndicator.hidden = true;
  callOptions.hidden = true;
  start.disabled = !capabilitiesLoaded;
  end.disabled = true;
  setStopReplyVisible(false);
  settingsFields.disabled = !capabilitiesLoaded;
  status.textContent = message;
  setConnectionState("已断开");
}

function cancelReply() {
  const call = active;
  if (!call?.replyCancel || !Number.isSafeInteger(call.replyId) || call.socket.readyState !== WebSocket.OPEN) return;
  const replyId = call.replyId;
  call.replyId = null;
  setManualTurnState(call);
  call.cancellingReplyId = replyId;
  setStopReplyVisible(false);
  call.discardSpeechStream = Boolean(call.speechStream);
  stopPlayback(call);
  reply.textContent = "—";
  status.textContent = "正在停止回复…";
  call.socket.send(JSON.stringify({type: "cancel_reply", reply_id: replyId}));
}

function skipEnrollment(call, reason) {
  if (active !== call || !call?.enrolling || call.socket.readyState !== WebSocket.OPEN) return;
  call.socket.send(JSON.stringify({type: "pvad_skip", reason}));
}

function play(call, pcm) {
  if (call.discardSpeechStream || !pcm.byteLength || pcm.byteLength % 2) return;
  if (call.speechStream) {
    recordFirstAudio(call, call.speechStream.replyId, pcm.byteLength);
    playSpeechChunk(call, pcm);
    return;
  }
  const pcmReceivedAt = call.context.currentTime;
  const metadata = call.nextSpeech;
  call.nextSpeech = null;
  if (!metadata) {
    hangup("收到无效的语音，通话已结束。");
    return;
  }
  if (call.replyCancel && metadata.reply_id !== call.replyId) return;
  recordFirstAudio(call, metadata.reply_id, pcm.byteLength);
  acknowledgeFirstPCM(call, metadata.reply_id, pcmReceivedAt);
  const samples = new Int16Array(pcm);
  const sound = call.context.createBuffer(1, samples.length, metadata.rate);
  const channel = sound.getChannelData(0);
  for (let i = 0; i < samples.length; i++) channel[i] = samples[i] / 32768;
  const source = call.context.createBufferSource();
  call.source = source;
  source.buffer = sound;
  source.connect(call.context.destination);
  const observer = observePlayback(call, source, metadata.reply_id, pcmReceivedAt);
  call.playbackProbe = observer;
  const startAt = call.context.currentTime;
  source.onended = () => {
    if (active !== call || call.source !== source) return;
    call.source = null;
    call.playbackProbe = null;
    call.replyId = null;
    setStopReplyVisible(false);
    if (observer) {
      observer.disconnect();
      // The render thread may have posted its notice just before the end callback.
      setTimeout(() => observer.port.close(), 250);
    }
    acknowledgePlaybackEnd(call, metadata.reply_id, startAt + sound.duration);
    setManualTurnState(call);
    status.textContent = "通话中 · 请说话";
  };
  status.textContent = "助手正在说话";
  source.start(startAt);
}

function acknowledgePlaybackEnd(call, replyId, endAt) {
  const event = {type: "played", reply_id: replyId};
  if (call.recording && endAt > 0) {
    event.context_rate = call.context.sampleRate;
    event.context_frame = Math.round(endAt * event.context_rate);
  }
  call.socket.send(JSON.stringify(event));
}

function finishSpeechStream(call, playback) {
  if (!playback.ended || playback.sources.size || call.speechStream !== playback) return;
  call.speechStream = null;
  playback.bus?.disconnect();
  if (call.playbackProbe) {
    const observer = call.playbackProbe;
    call.playbackProbe = null;
    observer.disconnect();
    setTimeout(() => observer.port.close(), 250);
  }
  if (call.replyId !== playback.replyId) return;
  call.replyId = null;
  setStopReplyVisible(false);
  acknowledgePlaybackEnd(call, playback.replyId, playback.nextAt);
  setManualTurnState(call);
  status.textContent = "通话中 · 请说话";
}

function playSpeechChunk(call, pcm) {
  const playback = call.speechStream;
  if (playback.replyId !== call.replyId || playback.ended || !pcm.byteLength) return;
  const currentTime = call.context.currentTime;
  if (!playback.bus) {
    acknowledgeFirstPCM(call, playback.replyId, currentTime);
    playback.bus = call.context.createGain();
    playback.bus.connect(call.context.destination);
    call.playbackProbe = observePlayback(call, playback.bus, playback.replyId, currentTime);
    status.textContent = "助手正在说话";
  }
  const samples = new Int16Array(pcm);
  const sound = call.context.createBuffer(1, samples.length, playback.rate);
  const channel = sound.getChannelData(0);
  for (let i = 0; i < samples.length; i++) channel[i] = samples[i] / 32768;
  const source = call.context.createBufferSource();
  source.buffer = sound;
  source.connect(playback.bus);
  playback.sources.add(source);
  source.onended = () => {
    playback.sources.delete(source);
    source.disconnect();
    finishSpeechStream(call, playback);
  };
  const startAt = Math.max(playback.nextAt, currentTime + 0.015);
  source.start(startAt);
  playback.nextAt = startAt + sound.duration;
}

function acknowledgeFirstPCM(call, replyId, receivedAt) {
  if (!call.recording || !Number.isSafeInteger(replyId) || call.socket.readyState !== WebSocket.OPEN) return;
  const rate = call.context.sampleRate;
  call.socket.send(JSON.stringify({type: "browser_first_pcm", reply_id: replyId,
                                  context_frame: Math.round(receivedAt * rate), context_rate: rate}));
}

function observePlayback(call, source, replyId, pcmReceivedAt) {
  if (!call.recording || !call.playbackObserver || !Number.isSafeInteger(replyId)) return null;
  let observer;
  try {
    observer = new AudioWorkletNode(call.context, "playback-observer", {outputChannelCount: [1]});
  } catch {
    return null;
  }
  observer.port.onmessage = ({data: frame}) => {
    observer.port.close();
    observer.disconnect();
    if (active !== call || call.socket.readyState !== WebSocket.OPEN) return;
    const milliseconds = (frame / call.context.sampleRate - pcmReceivedAt) * 1000;
    call.socket.send(JSON.stringify({type: "first_render", reply_id: replyId,
                                    context_frame: frame, context_rate: call.context.sampleRate,
                                    pcm_to_render_ms: Math.round(Math.max(0, milliseconds) * 100) / 100}));
  };
  source.connect(observer);
  observer.connect(call.context.destination);
  return observer;
}

async function begin() {
  if (active || !capabilitiesLoaded) return;
  if (!settingsForm.reportValidity()) return;
  if (!navigator.mediaDevices?.getUserMedia) {
    status.textContent = "请在支持麦克风的浏览器中通过 HTTPS 打开 WebCall。";
    return;
  }
  const settings = new URLSearchParams(new FormData(settingsForm));
  const mode = settings.get("mode");
  settings.delete("mode");
  settings.set("stream_audio", "1");
  settings.set("diagnostics", "1");
  if (skimRequested || segmentsRequested || mode === "segments") {
    settings.set(skimRequested ? "skim" : "segments", "1");
    settings.set("profile", "fusion");
    settings.set("pvad", "0");
    if (skimRequested) settings.set("denoise", "off");
  }
  if (settings.get("profile") === "focus") settings.set("pvad", "0");
  const call = {context: new AudioContext(), ready: false, dropped: false, captureClockFrames: 0,
                settings, startedAt: performance.now(), events: []};
  active = call;
  start.disabled = true;
  end.disabled = false;
  settingsFields.disabled = true;
  transcript.hidden = true;
  heard.textContent = reply.textContent = "—";
  status.textContent = "正在连接…";
  setConnectionState("正在连接");
  if (connectLatency) connectLatency.textContent = "—";
  if (firstAudioLatency) firstAudioLatency.textContent = "—";
  if (eventLog) eventLog.textContent = "等待事件…";
  try {
    await call.context.resume();
    status.textContent = "正在打开麦克风…";
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: false}
    });
    if (active !== call) {
      stream.getTracks().forEach(track => track.stop());
      return;
    }
    call.stream = stream;
    stream.getAudioTracks()[0].addEventListener("ended", () => {
      if (active === call) hangup("麦克风已断开。");
    });
    await call.context.audioWorklet.addModule("/assets/capture.js?v=2");
    call.playbackObserver = await call.context.audioWorklet.addModule("/assets/playback.js")
      .then(() => true, () => false);
    if (active !== call) return;

    status.textContent = "麦克风已打开 · 正在连接识别…";
    const scheme = location.protocol === "https:" ? "wss:" : "ws:";
    call.socketStartedAt = performance.now();
    const socket = new WebSocket(`${scheme}//${location.host}/call?${call.settings}`);
    call.socket = socket;
    socket.binaryType = "arraybuffer";
    socket.onmessage = ({data}) => {
      if (active !== call) return;
      if (typeof data !== "string") {
        play(call, data);
        return;
      }
      const event = JSON.parse(data);
      if (event.type === "turn_result") {
        const score = Number.isFinite(event.score) ? " · 声学 " + event.score.toFixed(2) : "";
        recordEvent(call, event.action, "停顿 " + formatDuration(event.silence_ms) + score);
        return;
      }
      if (event.type !== "input") recordEvent(call, event.type, Number.isSafeInteger(event.reply_id) ? `reply #${event.reply_id}` : "");
      if (event.type === "ready") {
        if (connectLatency) connectLatency.textContent = formatDuration(performance.now() - call.socketStartedAt);
        setConnectionState("已连接");
        const {sampleRate, channelCount, echoCancellation, noiseSuppression, autoGainControl} =
          stream.getAudioTracks()[0].getSettings();
        socket.send(JSON.stringify({type: "capture", sampleRate, channelCount, echoCancellation,
                                    noiseSuppression, autoGainControl}));
        call.ready = true;
        call.recording = event.recording;
        call.replyCancel = event.reply_cancel === true;
        call.manualTurn = event.manual_turn === true;
        setManualTurnState(call);
        call.enrolling = event.pvad_enrollment === true;
        skipPvad.hidden = !call.enrolling;
        if (call.enrolling) call.enrollmentTimer = setTimeout(() => skipEnrollment(call, "timeout"), 15000);
        if (event.segments) {
          status.textContent = "通话中 · 主动分句试用";
        } else if (event.skim) {
          status.textContent = "通话中 · SkiM 无声纹试用";
        } else {
          status.textContent = event.pvad_enrollment
            ? "正在注册目标声音 · 请靠近麦克风说「你好，接下来请听我的声音」，说完停一下"
            : "通话中 · 请说话";
        }
        callOptions.hidden = false;
        callOptions.textContent = event.voice_interrupt
          ? (echoCancellation === true
            ? "语音打断已启用。播报时可说「等一下」或「让我说」。"
            : "浏览器未确认回声消除，语音打断暂停，可使用「停止回复」。")
          : "语音打断已关闭，可使用「停止回复」。";
        const route = event.segments ? "主动分句" : (event.profile || call.settings.get("profile"));
        const denoise = event.denoise === "rnnoise" ? "RNNoise" : "未开启服务端降噪";
        callOptions.textContent += " 识别输入 · " + route + " / " + denoise;
        inputIndicator.hidden = false;
        recordingIndicator.hidden = !event.recording || event.pvad_enrollment === true;
        meter.value = 0;
        inputStatus.textContent = "等待麦克风送来声音…";
        call.lastInput = performance.now();
        call.lastAudible = call.lastInput;
        call.inputWatch = setInterval(() => {
          if (performance.now() - call.lastInput > 2500) {
            meter.value = 0;
            inputStatus.textContent = "未收到麦克风音频，请检查输入设备。";
          }
        }, 500);
      } else if (event.type === "manual_turn") {
        setManualTurnState(call, event.state);
        if (event.state === "review") {
          call.manualReviewId = event.review_id;
          transcript.hidden = false;
          heard.textContent = event.text;
          reply.textContent = "—";
        } else if (event.state === "discarded" || event.state === "gap") {
          heard.textContent = "—";
        }
        const messages = {
          recording: "请说话 · 说完点「检查转写」",
          review: event.source === "asr_fallback" ? "已用本机恢复转写，请核对后发送。" : "请核对这段转写，再确认发送。",
          discarded: "已取消 · 可以重新开始手动说话。",
          finalizing: "正在完成本轮转写…",
          busy: "请等当前回复结束后再开始手动说话。",
          empty: "这一段没有识别出文字，请重新开始。",
          gap: "录音中断，请重新开始手动说话。",
          expired: "手动录音超过 12 秒，请重新开始。",
        };
        if (messages[event.state]) status.textContent = messages[event.state];
      } else if (event.type === "pvad_enrollment") {
        call.enrolling = false;
        skipPvad.hidden = true;
        clearTimeout(call.enrollmentTimer);
        recordingIndicator.hidden = !call.recording;
        if (event.state === "ready") {
          status.textContent = "通话中 · pVAD 已开启";
        } else if (event.state === "fallback") {
          status.textContent = event.reason === "manual"
            ? "已跳过声纹注册 · 请说话"
            : "未完成声纹注册，已改用普通判停 · 请说话";
        }
      } else if (event.type === "input") {
        const now = performance.now();
        call.lastInput = now;
        meter.value = event.rms;
        if (event.rms >= Number(call.settings.get("min_rms") || 0.006)) call.lastAudible = now;
        inputStatus.textContent = now - call.lastAudible <= 1500
          ? "麦克风已连接"
          : "声音很轻或暂时安静，请靠近麦克风试一句。";
      } else if (event.type === "thinking") {
        call.replyStartedAt = performance.now();
        call.firstAudioReplyId = null;
        call.replyId = event.reply_id ?? null;
        setManualTurnState(call);
        setStopReplyVisible(call.replyCancel && Number.isSafeInteger(call.replyId));
        transcript.hidden = false;
        heard.textContent = event.text || "—";
        status.textContent = "正在回答…";
      } else if (event.type === "speech") {
        call.discardSpeechStream = false;
        call.nextSpeech = event;
        if (!call.replyCancel || event.reply_id === call.replyId) reply.textContent = event.text;
      } else if (event.type === "speech_start") {
        call.discardSpeechStream = false;
        call.speechStream = {replyId: event.reply_id, rate: event.rate, sources: new Set(),
                             nextAt: 0, ended: false};
        if (event.reply_id === call.replyId) reply.textContent = event.text;
      } else if (event.type === "speech_end") {
        if (call.speechStream?.replyId === event.reply_id) {
          call.speechStream.ended = true;
          finishSpeechStream(call, call.speechStream);
        }
      } else if (event.type === "reply_cancelled") {
        if (call.cancellingReplyId === event.reply_id) {
          call.cancellingReplyId = null;
          if (call.replyId === null) status.textContent = "已停止 · 请说话";
        }
      } else if (event.type === "reply_interrupted") {
        if (call.replyId === event.reply_id) {
          call.discardSpeechStream = Boolean(call.speechStream);
          call.replyId = null;
          setManualTurnState(call);
          stopPlayback(call);
          setStopReplyVisible(false);
          status.textContent = "已停止播报 · 请继续说";
        }
      } else if (event.type === "error") {
        if (call.replyCancel && event.reply_id !== undefined && event.reply_id !== call.replyId) return;
        call.replyId = null;
        setManualTurnState(call);
        stopPlayback(call);
        setStopReplyVisible(false);
        status.textContent = event.message + " 你可以继续说话。";
      }
    };
    socket.onclose = event => {
      recordEvent(call, "socket_close", event.reason || "无原因");
      if (active === call) hangup(event.reason || "连接已结束。");
    };
    const input = call.context.createMediaStreamSource(stream);
    const capture = new AudioWorkletNode(call.context, "pcm-capture", {
      numberOfOutputs: 0, processorOptions: {captureClock: true}
    });
    call.capture = capture;
    capture.port.onmessage = ({data}) => {
      if (active !== call || !call.ready || socket.readyState !== WebSocket.OPEN) return;
      if (socket.bufferedAmount > 8 * 1024) {
        call.dropped = true;
        return;
      }
      if (call.dropped) {
        socket.send(JSON.stringify({type: "gap"}));
        call.dropped = false;
        call.captureClockFrames = 0;
      }
      socket.send(data.pcm ?? data);
      if (call.recording && Number.isFinite(data.contextFrame)) {
        if (call.captureClockFrames === 0) {
          // FIFO ordering puts this anchor at the end of the preceding WAV block.
          socket.send(JSON.stringify({type: "capture_clock", context_frame: data.contextFrame,
                                      context_rate: call.context.sampleRate}));
        }
        call.captureClockFrames = (call.captureClockFrames + 1) % 4;
      }
    };
    input.connect(capture);
  } catch (error) {
    if (active === call) hangup(error.name === "NotAllowedError" ? "需要允许使用麦克风。" : `通话启动失败：${error.message}`);
  }
}

start.addEventListener("click", begin);
end.addEventListener("click", () => hangup());
stopReply?.addEventListener("click", cancelReply);
skipPvad.addEventListener("click", () => skipEnrollment(active, "manual"));
manualTurn.addEventListener("click", () => toggleManualTurn());
manualDiscard.addEventListener("click", () => toggleManualTurn(true));
window.addEventListener("pagehide", () => hangup());
