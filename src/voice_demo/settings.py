"""Validate per-call settings shared by the CLI and the browser."""

from dataclasses import dataclass, replace
from math import isfinite

from .policy import DEFAULT_PROFILE, FOCUS_PROFILE, FUSION_PROFILE
from .turn import DEFAULT_MIN_RMS

PROFILES = ("fixed-vad", "smart-turn", DEFAULT_PROFILE, FOCUS_PROFILE, "hybrid-turn", FUSION_PROFILE)
DENOISERS = ("off", "rnnoise")


def _switch(value, default):
    if value is None:
        return default
    if value not in ("0", "1"):
        raise ValueError("开关设置无效。")
    return value == "1"


@dataclass(frozen=True)
class CallSettings:
    profile: str = DEFAULT_PROFILE
    min_rms: float = DEFAULT_MIN_RMS
    denoise: str = "off"
    min_pause_ms: int = 256
    confirmation_ms: int = 900
    voice_interrupt: bool = False
    pvad: bool = False
    pvad_threshold: float = .30
    pvad_hold_ms: int = 256

    def with_query(self, query, *, has_semantic, has_rnnoise, has_pvad=False):
        try:
            settings = replace(
                self,
                profile=query.get("profile", self.profile),
                min_rms=float(query.get("min_rms", self.min_rms)),
                denoise=query.get("denoise", self.denoise),
                min_pause_ms=int(query.get("min_pause_ms", self.min_pause_ms)),
                confirmation_ms=int(query.get("confirmation_ms", self.confirmation_ms)),
                voice_interrupt=_switch(query.get("voice_interrupt"), self.voice_interrupt),
                pvad=_switch(query.get("pvad"), self.pvad),
                pvad_threshold=float(query.get("pvad_threshold", self.pvad_threshold)),
                pvad_hold_ms=int(query.get("pvad_hold_ms", self.pvad_hold_ms)),
            )
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("音频设置包含无效数值。") from error
        if settings.profile not in PROFILES or settings.denoise not in DENOISERS:
            raise ValueError("未知的判停或降噪方式。")
        if not isfinite(settings.min_rms) or not 0 < settings.min_rms < 1:
            raise ValueError("近讲音量门槛须介于 0 和 1 之间。")
        if not 250 <= settings.min_pause_ms <= 800:
            raise ValueError("快速提交停顿须介于 250 和 800 毫秒之间。")
        if not settings.min_pause_ms <= settings.confirmation_ms <= 1600:
            raise ValueError("低分确认停顿须大于等于快速提交停顿，且不超过 1600 毫秒。")
        if settings.profile == FUSION_PROFILE and not has_semantic:
            raise ValueError("FireRedChat 模型不可用。")
        if settings.denoise == "rnnoise" and not has_rnnoise:
            raise ValueError("RNNoise 降噪不可用。")
        if settings.profile == FOCUS_PROFILE and settings.pvad:
            raise ValueError("Focus 无声纹近讲不支持同时注册声纹。")
        if settings.pvad and not has_pvad:
            raise ValueError("pVAD 模型不可用。")
        if not .10 <= settings.pvad_threshold <= .80 or not 0 <= settings.pvad_hold_ms <= 640:
            raise ValueError("pVAD 阈值须介于 0.10 和 0.80 之间，语音保留时间须介于 0 和 640 毫秒之间。")
        return settings
