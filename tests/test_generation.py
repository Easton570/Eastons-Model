"""Test sampling, EOS, sliding context, and mode restoration with controlled predictions."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from gpt2.generation import generate, top_k_filter


class ScriptedModel(nn.Module):
    def __init__(self, next_logits=None, context_length=4):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.config = SimpleNamespace(max_seq_len=context_length, vocab_size=6)
        self.contexts = []
        self.next_logits = next_logits

    def forward(self, tokens):
        assert not self.training
        self.contexts.append(tokens.detach().clone())
        logits = torch.zeros((*tokens.shape, 6), device=tokens.device)
        if self.next_logits is None:
            logits[..., 3] = 10
        else:
            logits[:, -1] = self.next_logits(tokens)
        return logits


def test_top_k_keeps_exactly_k_even_with_ties_and_preserves_input():
    scores = torch.tensor([[1.0, 4.0, 2.0, 3.0], [2.0, 2.0, 2.0, 2.0]])
    original = scores.clone()
    filtered = top_k_filter(scores, 2)
    assert torch.isfinite(filtered).sum(dim=-1).tolist() == [2, 2]
    assert filtered[0, 1] == 4 and filtered[0, 3] == 3
    torch.testing.assert_close(scores, original)
    torch.testing.assert_close(top_k_filter(scores, 0), original)
    torch.testing.assert_close(top_k_filter(scores, None), original)
    torch.testing.assert_close(top_k_filter(scores, 100), original)


@pytest.mark.parametrize('sampling', [False, True])
def test_greedy_or_zero_temperature_selects_argmax(sampling):
    model = ScriptedModel()
    ids = torch.tensor([[1, 2]])
    output = generate(model, ids, max_new_tokens=3, temperature=0,
                      do_sample=sampling, eos_token_id=None)
    assert output.tolist() == [[1, 2, 3, 3, 3]]
    assert model.training
    assert ids.tolist() == [[1, 2]]


def test_seeded_sampling_is_reproducible_and_top_one_is_deterministic():
    model = ScriptedModel(lambda tokens: torch.tensor(
        [0., 1., 2., 3., 4., 5.]).expand(tokens.size(0), -1))
    def sample(seed, top_k):
        return generate(model, torch.tensor([[1]]), max_new_tokens=20,
                        temperature=1.2, top_k=top_k, eos_token_id=None,
                        generator=torch.Generator().manual_seed(seed))
    assert torch.equal(sample(42, 3), sample(42, 3))
    assert not torch.equal(sample(42, 3), sample(43, 3))
    assert sample(42, 1).tolist() == [[1] + [5] * 20]


def test_finished_rows_stay_finished_until_whole_batch_stops():
    def predictions(tokens):
        logits = torch.full((tokens.size(0), 6), -10.)
        for row, sequence in enumerate(tokens.tolist()):
            token = 4 if sequence[0] == 1 or len(sequence) >= 2 else 3
            logits[row, token] = 10
        return logits
    model = ScriptedModel(predictions)
    output = generate(model, torch.tensor([[1], [2]]), max_new_tokens=10,
                      do_sample=False, eos_token_id=4)
    assert output.tolist() == [[1, 4, 4], [2, 3, 4]]
    assert len(model.contexts) == 2


def test_context_window_crops_left_but_output_keeps_full_prompt():
    model = ScriptedModel(context_length=3)
    output = generate(model, torch.tensor([[0, 1, 2, 4, 5]]),
                      max_new_tokens=3, do_sample=False, eos_token_id=None)
    assert output.tolist() == [[0, 1, 2, 4, 5, 3, 3, 3]]
    assert [context.tolist() for context in model.contexts] == [
        [[2, 4, 5]], [[4, 5, 3]], [[5, 3, 3]]]


def test_zero_tokens_never_calls_model_and_restores_eval():
    model = ScriptedModel().eval()
    output = generate(model, torch.tensor([[1]]), max_new_tokens=0,
                      eos_token_id=None)
    assert output.tolist() == [[1]] and not model.contexts
    assert not model.training


def test_exception_restores_training_mode():
    def crash(tokens):
        raise RuntimeError('intentional failure')
    model = ScriptedModel(crash)
    with pytest.raises(RuntimeError, match='intentional failure'):
        generate(model, torch.tensor([[1]]), eos_token_id=None)
    assert model.training


@pytest.mark.parametrize('options', [
    {'temperature': -1}, {'temperature': float('nan')},
    {'temperature': float('inf')}, {'top_k': -1}, {'top_k': 1.5},
    {'max_new_tokens': -1}, {'max_new_tokens': True},
    {'eos_token_id': 6}, {'eos_token_id': -1},
    {'stop_strings': ['Human:']},
])
def test_invalid_generation_options_fail_clearly(options):
    kwargs = {'eos_token_id': None}
    kwargs.update(options)
    with pytest.raises(ValueError):
        generate(ScriptedModel(), torch.tensor([[1]]), **kwargs)


def test_stop_string_is_checked_only_in_new_completion():
    class Tokenizer:
        def decode(self, ids, skip_special_tokens=False):
            return ''.join({0: 'STOP', 3: 'S', 4: 'T', 5: 'OP'}[i] for i in ids)
    def predictions(tokens):
        logits = torch.full((1, 6), -10.)
        next_id = [3, 4, 5][min(len(tokens[0]) - 1, 2)]
        logits[0, next_id] = 10
        return logits
    model = ScriptedModel(predictions, context_length=16)
    output = generate(model, torch.tensor([[0]]), max_new_tokens=10,
                      eos_token_id=None, do_sample=False,
                      tokenizer=Tokenizer(), stop_strings=('STOP',))
    assert output.tolist() == [[0, 3, 4, 5]]
