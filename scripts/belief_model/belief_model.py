"""
LSTM-based belief model with categorical decoder (JAX/Flax).

Encoder:  LSTM that maps a sequence of observations to context vectors.
Decoder:  MLP that predicts each hidden-state component as categorical
          (cross-entropy loss).

Component types are specified via `component_configs`:
    ("categorical", vocab_size, value_offset)

Ported from the grounded-belief codebase (Johnny Liu).
"""

import jax
import jax.numpy as jnp
import flax.linen as nn
from typing import Tuple, Sequence

# Type alias for component config entries
CategoricalConfig = Tuple[str, int, int]   # ("categorical", vocab_size, value_offset)


class BeliefEncoder(nn.Module):
    """LSTM encoder: observations -> context vectors."""
    hidden_size: int = 256

    @nn.compact
    def __call__(self, obs_seq, initial_state=None):
        """
        Args:
            obs_seq: (batch, seq_len, obs_dim)
            initial_state: optional carry for the LSTM
        Returns:
            contexts: (batch, seq_len, hidden_size)
            final_state: LSTM carry
        """
        batch_size = obs_seq.shape[0]

        cell = nn.OptimizedLSTMCell(features=self.hidden_size)
        if initial_state is None:
            initial_state = cell.initialize_carry(
                jax.random.PRNGKey(0), (batch_size, obs_seq.shape[-1])
            )

        scan_fn = nn.scan(
            nn.OptimizedLSTMCell,
            variable_broadcast="params",
            split_rngs={"params": False},
            in_axes=1,
            out_axes=1,
        )(features=self.hidden_size)

        final_state, contexts = scan_fn(initial_state, obs_seq)
        return contexts, final_state


class BeliefDecoder(nn.Module):
    """MLP decoder with per-component categorical heads."""
    hidden_size: int = 256
    component_configs: Sequence[CategoricalConfig] = ()

    @nn.compact
    def __call__(self, context, rng=None):
        """
        Args:
            context: (batch, hidden_size)
            rng: PRNGKey for sampling at inference time (argmax if None).
        Returns:
            outputs: dict with "logits_i" -> (batch, vocab_size) per component
            samples: (batch, num_components) — predicted values
        """
        # Shared trunk
        x = nn.relu(nn.Dense(self.hidden_size, name="trunk_0")(context))
        x = nn.relu(nn.Dense(self.hidden_size, name="trunk_1")(x))

        output_size = sum(cfg[1] for cfg in self.component_configs)
        raw = nn.Dense(output_size, name="head")(x)

        # Split raw outputs per component
        outputs = {}
        samples_list = []
        offset = 0
        for i, cfg in enumerate(self.component_configs):
            vocab_size = cfg[1]
            value_offset = cfg[2]
            logits_i = raw[:, offset:offset + vocab_size]
            offset += vocab_size
            outputs[f"logits_{i}"] = logits_i

            if rng is not None:
                rng, sub_rng = jax.random.split(rng)
                token = jax.random.categorical(sub_rng, logits_i, axis=-1)
            else:
                token = jnp.argmax(logits_i, axis=-1)
            samples_list.append((token - value_offset).astype(jnp.float32))

        samples = jnp.stack(samples_list, axis=-1)  # (batch, num_components)
        return outputs, samples


class BeliefModel(nn.Module):
    """Full belief model: encoder + categorical decoder."""
    encoder_hidden: int = 256
    decoder_hidden: int = 256
    component_configs: Sequence[CategoricalConfig] = ()

    def setup(self):
        self.obs_embed = nn.Dense(self.encoder_hidden)
        self.encoder = BeliefEncoder(hidden_size=self.encoder_hidden)
        self.decoder = BeliefDecoder(
            hidden_size=self.decoder_hidden,
            component_configs=self.component_configs,
        )

    @property
    def num_components(self):
        return len(self.component_configs)

    def __call__(self, obs_seq, targets, rng=None):
        """
        Training forward pass.

        Args:
            obs_seq: (batch, seq_len, obs_dim)
            targets: (batch, seq_len, num_components)
            rng: unused during training
        Returns:
            loss: scalar
            (per_component_loss, per_component_acc): tuple of (num_components,) arrays
        """
        batch, seq_len, _ = obs_seq.shape
        num_comp = self.num_components

        embedded = nn.relu(self.obs_embed(obs_seq.astype(jnp.float32)))
        contexts, _ = self.encoder(embedded)

        ctx_flat = contexts.reshape(batch * seq_len, -1)
        tgt_flat = targets.reshape(batch * seq_len, num_comp).astype(jnp.float32)

        outputs, _ = self.decoder(ctx_flat)

        comp_losses = []
        comp_accs = []
        for i, cfg in enumerate(self.component_configs):
            tgt_i = tgt_flat[:, i]
            vocab_size = cfg[1]
            value_offset = cfg[2]
            logits_i = outputs[f"logits_{i}"]
            tgt_idx = (tgt_i + value_offset).astype(jnp.int32)
            tgt_idx = jnp.clip(tgt_idx, 0, vocab_size - 1)
            log_probs = jax.nn.log_softmax(logits_i, axis=-1)
            loss_i = -log_probs[jnp.arange(tgt_idx.shape[0]), tgt_idx]
            preds = jnp.argmax(logits_i, axis=-1)
            acc_i = (preds == tgt_idx).astype(jnp.float32)

            comp_losses.append(jnp.mean(loss_i))
            comp_accs.append(jnp.mean(acc_i))

        per_comp_loss = jnp.stack(comp_losses)
        per_comp_acc = jnp.stack(comp_accs)
        mean_loss = jnp.mean(per_comp_loss)

        return mean_loss, (per_comp_loss, per_comp_acc)

    def init_carry(self, batch_size=1):
        """Return a zero-initialized LSTM carry for streaming inference."""
        c = jnp.zeros((batch_size, self.encoder_hidden))
        h = jnp.zeros((batch_size, self.encoder_hidden))
        return (c, h)

    def step_encode(self, obs, carry):
        """Process a single observation and update the encoder LSTM carry.

        Args:
            obs: (batch, obs_dim) — single-step observation
            carry: LSTM carry tuple (c, h)
        Returns:
            context: (batch, encoder_hidden) — context vector for this timestep
            new_carry: updated LSTM carry
        """
        embedded = nn.relu(self.obs_embed(obs.astype(jnp.float32)))
        embedded = embedded[:, None, :]  # (batch, 1, hidden)
        contexts, new_carry = self.encoder(embedded, initial_state=carry)
        context = contexts[:, 0, :]  # (batch, hidden)
        return context, new_carry

    def decode_belief(self, context, rng=None):
        """Decode a belief state estimate from an encoder context vector.

        Args:
            context: (batch, encoder_hidden)
            rng: PRNGKey to sample per-component values; argmax if None
        Returns:
            sample: (batch, num_components) — predicted hidden state values
        """
        _, samples = self.decoder(context, rng=rng)
        return samples

    def predict_probs(self, obs_seq):
        """Forward pass returning concatenated softmax probabilities.

        Args:
            obs_seq: (batch, seq_len, obs_dim)
        Returns:
            probs: (batch, seq_len, sum(vocab_sizes)) float32
        """
        batch, seq_len, _ = obs_seq.shape
        embedded = nn.relu(self.obs_embed(obs_seq.astype(jnp.float32)))
        contexts, _ = self.encoder(embedded)
        ctx_flat = contexts.reshape(batch * seq_len, -1)
        outputs, _ = self.decoder(ctx_flat)

        prob_parts = []
        for i, cfg in enumerate(self.component_configs):
            logits_i = outputs[f"logits_{i}"]
            prob_parts.append(jax.nn.softmax(logits_i, axis=-1))

        total_dim = sum(cfg[1] for cfg in self.component_configs)
        return jnp.concatenate(prob_parts, axis=-1).reshape(batch, seq_len, total_dim)
