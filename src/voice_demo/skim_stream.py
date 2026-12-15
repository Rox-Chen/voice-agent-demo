"""Run the causal ESPnet SkiM checkpoint on successive 16 kHz PCM blocks."""

from collections import OrderedDict

import numpy as np

from .blind_stream import TrackStitch


class SkiMStream:
    # Two 31-tap linear-phase filters at the microphone sample rate.
    filter_delay = 30

    def __init__(self, config, checkpoint):
        import torch
        import yaml
        from espnet2.enh.decoder.conv_decoder import ConvDecoder
        from espnet2.enh.encoder.conv_encoder import ConvEncoder
        from espnet2.enh.separator.skim_separator import SkiMSeparator
        from scipy.signal import firwin, lfilter

        spec = yaml.safe_load(config.read_text())
        conf = spec["separator_conf"]
        if (spec["sample_rate"] != 8000 or (spec["encoder"], spec["separator"], spec["decoder"]) !=
                ("conv", "skim", "conv") or not conf.get("causal") or conf.get("seg_overlap")
                or conf["num_spk"] != 2 or conf.get("predict_noise", False)):
            raise ValueError("Expected the causal two-source 8 kHz convolutional SkiM configuration")
        encoder = ConvEncoder(**spec["encoder_conf"])
        decoder = ConvDecoder(**spec["decoder_conf"])
        if ((encoder.kernel_size, encoder.stride) != (8, 4)
                or (decoder.kernel_size, decoder.stride) != (8, 4)):
            raise ValueError("Expected an eight-sample window and a four-sample hop")
        torch.set_num_threads(1)
        self.torch = torch
        self.model = torch.nn.ModuleDict(OrderedDict(
            encoder=encoder, separator=SkiMSeparator(encoder.output_dim, **conf), decoder=decoder))
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model.load_state_dict(weights, strict=True)
        self.model.eval()
        self.filter = lfilter
        self.taps = firwin(self.filter_delay + 1, .46).astype(np.float32)
        self.reset()

    def reset(self):
        self.stitch = TrackStitch(4)
        self.pending = np.empty(0, dtype=np.float32)
        self.down_state = np.zeros(self.filter_delay, dtype=np.float32)
        self.up_state = np.zeros((2, self.filter_delay), dtype=np.float32)
        self.segment = None
        self.memory = None
        self.segment_position = 0
        self.discard = self.filter_delay

    def feed(self, samples):
        if samples.ndim != 1 or not len(samples) or len(samples) % 2:
            raise ValueError("Expected a non-empty PCM block containing an even number of samples")
        raw, self.down_state = self.filter(self.taps, [1.], samples, zi=self.down_state)
        pending = np.concatenate((self.pending, raw[::2])).astype(np.float32, copy=False)
        if len(pending) < 8:
            self.pending = pending
            return np.empty((2, 0), dtype=np.float32)
        torch = self.torch
        with torch.inference_mode():
            encoded = self.model["encoder"].forward_streaming(torch.from_numpy(pending)[None])
            masks = self._masks(encoded)
            spectra = (masks * encoded).squeeze(1).transpose(1, 2)
            decoded = self.model["decoder"].convtrans1d(spectra)[:, 0].numpy()
        self.pending = pending[encoded.shape[1] * 4:].copy()
        merged = self.stitch.feed(decoded)
        upsampled = np.zeros((2, 2 * merged.shape[1]), dtype=np.float32)
        upsampled[:, ::2] = merged
        audio, self.up_state = self.filter(2 * self.taps, [1.], upsampled, axis=1, zi=self.up_state)
        discard = min(self.discard, audio.shape[1])
        self.discard -= discard
        return audio[:, discard:].astype(np.float32, copy=False)

    def _masks(self, features):
        """Batch causal steps within each SkiM segment, keeping the upstream recurrence."""
        separator = self.model["separator"]
        skim = separator.skim
        if self.memory is None:
            self.segment = [None] * skim.num_blocks
            self.memory = [[None, None] for _ in skim.mem_lstms]
        outputs = []
        index = 0
        while index < features.shape[1]:
            if self.segment_position == skim.segment_size:
                next_segment = [None] * skim.num_blocks
                for layer, memory in enumerate(skim.mem_lstms):
                    next_segment[layer + 1], self.memory[layer] = memory.forward_one_step(
                        self.segment[layer], self.memory[layer])
                self.segment = next_segment
                self.segment_position = 0
            count = min(features.shape[1] - index, skim.segment_size - self.segment_position)
            signal = features[:, index:index + count]
            for layer, recurrent in enumerate(skim.seg_lstms):
                signal, self.segment[layer] = recurrent(signal, self.segment[layer])
            outputs.append(skim.output_fc(signal.transpose(1, 2)).transpose(1, 2))
            self.segment_position += count
            index += count
        logits = self.torch.cat(outputs, dim=1)
        return separator.nonlinear(logits.view(1, features.shape[1], features.shape[2], 2)).permute(3, 0, 1, 2)
