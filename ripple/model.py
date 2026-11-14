# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, ClassVar, cast

import numpy as np
from max import tree
from max.driver import Buffer
from max.pipelines.context import TextContext
from max.pipelines.lib import (
    ModelInputs,
    ModelOutputs,
    ModuleV3PipelineModelWithKVCache,
)

from .batch_processor import RippleBatchProcessor
from .model_config import RippleConfig
from .ripple import Ripple

logger = logging.getLogger("max.pipelines")


@dataclass
class RippleInputs(ModelInputs):
    """Ripple BF16 single-device ModuleV3 integration for MAX 26.7."""

    tokens: Buffer
    """Ripple BF16 single-device ModuleV3 integration for MAX 26.7."""

    input_row_offsets: Buffer
    """Ripple BF16 single-device ModuleV3 integration for MAX 26.7."""

    return_n_logits: Buffer
    """Ripple BF16 single-device ModuleV3 integration for MAX 26.7."""


class RippleModel(
    ModuleV3PipelineModelWithKVCache[TextContext],
):
    """Ripple BF16 single-device ModuleV3 integration for MAX 26.7."""

    model_config_cls: ClassVar[type[Any]] = RippleConfig
    batch_processor_cls: ClassVar[type[RippleBatchProcessor]] = RippleBatchProcessor

    def _prepare_state_dict(self, state_dict, model_config):
        state_dict = super()._prepare_state_dict(state_dict, model_config)
        self._checkpoint_keys = set(state_dict)
        return state_dict

    def _create_model_config(self, state_dict: dict[str, Any]) -> Any:
        model_config = RippleConfig.initialize(
            self.pipeline_config, max_seq_len=self.max_seq_len
        )
        model_config.finalize(
            huggingface_config=self.huggingface_config,
            state_dict=state_dict,
            return_logits=self.return_logits,
        )
        return model_config

    def _instantiate_module(self, model_config: Any) -> Any:
        nn_model = Ripple(model_config, self.kv_params)
        nn_model.to(self.devices[0])
        names = {name for name, _ in nn_model.parameters}
        if names != self._checkpoint_keys:
            raise ValueError(
                f"Ripple weight coverage: missing={sorted(names - self._checkpoint_keys)[:8]}, unused={sorted(self._checkpoint_keys - names)[:8]}"
            )
        logger.info("Ripple state-dict audit: all %s tensors consumed", len(names))
        return nn_model

    def execute(self, model_inputs: ModelInputs) -> ModelOutputs:
        """Ripple BF16 single-device ModuleV3 integration for MAX 26.7."""
        model_inputs = cast(RippleInputs, model_inputs)
        curr_kv_cache_inputs = model_inputs.kv_cache_inputs
        assert curr_kv_cache_inputs is not None

        if isinstance(model_inputs.input_row_offsets, np.ndarray):
            input_row_offsets = Buffer.from_numpy(model_inputs.input_row_offsets).to(
                self.devices[0]
            )
        else:
            input_row_offsets = model_inputs.input_row_offsets

        model_outputs = self.model(
            model_inputs.tokens,
            model_inputs.return_n_logits,
            input_row_offsets,
            *tree.leaves(curr_kv_cache_inputs),
        )
        import os

        if os.environ.get("RIPPLE_DUMP_DIR"):
            from pathlib import Path

            from max.pipelines.lib import ModuleV3Outputs

            dump = Path(os.environ["RIPPLE_DUMP_DIR"])
            dump.mkdir(parents=True, exist_ok=True)
            index = getattr(self, "_dump_index", 0)
            self._dump_index = index + 1
            np.save(
                dump / f"logits-{index:05d}.npy",
                model_outputs.next_token_logits.to_numpy(),
            )
            np.save(dump / f"tokens-{index:05d}.npy", model_inputs.tokens.to_numpy())
            if model_outputs.hidden_states is not None:
                np.save(
                    dump / f"layers-{index:05d}.npy",
                    model_outputs.hidden_states.to_numpy(),
                )
            model_outputs = ModuleV3Outputs(
                next_token_logits=model_outputs.next_token_logits,
                logits=model_outputs.logits,
                logit_offsets=model_outputs.logit_offsets,
            )
        return self._to_model_outputs(model_outputs)
