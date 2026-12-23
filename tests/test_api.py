"""Tests of the OpenAI-compatible REST API (supreme_robot.api), driven with the
openai package as a client, like a real user would."""

import unittest

import torch
import torch.nn as nn
from fastapi.testclient import TestClient
from openai import BadRequestError, OpenAI

from supreme_robot.api import Generator, create_app
from supreme_robot.chat import build_prompt_ids
from supreme_robot.generate import sample_next_token
from supreme_robot.gpt_model import SupremeGPTModel
from supreme_robot.instruct_data import END_OF_TEXT
from supreme_robot.streaming_data_loader import get_tokenizer

TOKENIZER = get_tokenizer()
VOCAB = TOKENIZER.n_vocab


class ScriptedModel(nn.Module):
    """Stand-in for the GPT: whatever the prompt, it "writes" the given text
    token by token (greedy and sampled alike), so answers are known."""

    def __init__(self, text, end=True):
        super().__init__()
        self.script = TOKENIZER.encode_ordinary(text) + ([END_OF_TEXT] if end else [])
        self.prompt_len = None
        self.dummy = nn.Parameter(torch.zeros(1))  # device lookup in stream_tokens

    def forward(self, idx):
        if self.prompt_len is None or idx.shape[1] <= self.prompt_len:
            self.prompt_len = idx.shape[1]
        step = idx.shape[1] - self.prompt_len
        token = self.script[step] if step < len(self.script) else END_OF_TEXT
        logits = torch.full((idx.shape[0], idx.shape[1], VOCAB), -1e9)
        logits[:, -1, token] = 1e9
        return logits


def _client(model, mode="conversation", context_length=128, **kwargs):
    cfg = {"context_length": context_length, "vocab_size": VOCAB}
    generator = Generator(model, cfg, TOKENIZER, mode, "test-model", **kwargs)
    http = TestClient(create_app(generator))
    return OpenAI(base_url="http://testserver/v1", api_key="unused", http_client=http), http


class TestRestApi(unittest.TestCase):
    def ask(self, client, text="Hello!", **kwargs):
        return client.chat.completions.create(
            model="anything", messages=[{"role": "user", "content": text}], **kwargs)

    def test_chat_completion_like_on_the_slides(self):
        model = ScriptedModel("Hi, I am a robot.")
        client, _ = _client(model)
        response = client.chat.completions.create(
            model="my-custom-model-v1",
            messages=[{"role": "developer", "content": "You are a helpful assistant."},
                      {"role": "user", "content": "Hello!"}])
        self.assertEqual(response.object, "chat.completion")
        self.assertEqual(response.model, "test-model")
        self.assertEqual(response.choices[0].message.role, "assistant")
        self.assertEqual(response.choices[0].message.content, "Hi, I am a robot.")
        self.assertEqual(response.choices[0].finish_reason, "stop")
        n_answer = len(TOKENIZER.encode_ordinary("Hi, I am a robot."))
        self.assertEqual(response.usage.completion_tokens, n_answer)
        self.assertEqual(response.usage.total_tokens,
                         response.usage.prompt_tokens + n_answer)

    def test_prompt_is_in_the_trained_chat_format(self):
        seen = []

        class Recording(ScriptedModel):
            def forward(self, idx):
                seen.append(idx[0].tolist())
                return super().forward(idx)

        client, _ = _client(Recording("ok"))
        client.chat.completions.create(model="m", messages=[
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
            {"role": "user", "content": "Bye"}])
        prompt = TOKENIZER.decode(seen[0])
        self.assertEqual(prompt, "<|system|>\nBe brief.\n<|user|>\nHi\n<|assistant|>\n"
                                 "Hello<|endoftext|><|user|>\nBye\n<|assistant|>\n")

    def test_streaming(self):
        client, _ = _client(ScriptedModel("One two three four."))
        chunks = list(self.ask(client, stream=True, stream_options={"include_usage": True}))
        text = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
        self.assertEqual(text, "One two three four.")
        self.assertEqual(chunks[0].choices[0].delta.role, "assistant")
        finish = [c.choices[0].finish_reason for c in chunks if c.choices]
        self.assertEqual(finish[-1], "stop")
        self.assertTrue(all(f is None for f in finish[:-1]))
        self.assertEqual(chunks[-1].choices, [])
        self.assertGreater(chunks[-1].usage.completion_tokens, 0)

    def test_max_tokens_gives_finish_reason_length(self):
        client, _ = _client(ScriptedModel("one two three four five six seven", end=False))
        response = self.ask(client, max_tokens=3)
        self.assertEqual(response.choices[0].finish_reason, "length")
        self.assertEqual(response.usage.completion_tokens, 3)
        self.assertEqual(response.choices[0].message.content, "one two three")

    def test_stop_sequences(self):
        # The user's stop sequence, and the model starting the next turn
        client, _ = _client(ScriptedModel("Paris. END more text"))
        response = self.ask(client, stop="END")
        self.assertEqual(response.choices[0].message.content, "Paris.")
        self.assertEqual(response.choices[0].finish_reason, "stop")

        client, _ = _client(ScriptedModel("Fine.\n<|user|>\nAnd you?"))
        streamed = "".join(c.choices[0].delta.content or ""
                           for c in self.ask(client, stream=True) if c.choices)
        self.assertEqual(streamed.strip(), "Fine.")

    def test_base_model_chat_mode_gets_default_system_prompt(self):
        seen = []

        class Recording(ScriptedModel):
            def forward(self, idx):
                seen.append(idx[0].tolist())
                return super().forward(idx)

        client, _ = _client(Recording("Hello there.\nUser: hi"), mode="chat")
        response = self.ask(client, "Hi")
        self.assertEqual(response.choices[0].message.content, "Hello there.")
        prompt = TOKENIZER.decode(seen[0])
        self.assertTrue(prompt.endswith("\n\nUser: Hi\nAssistant:"))
        self.assertIn("helpful, friendly AI assistant", prompt)

    def test_long_conversation_drops_oldest_turns(self):
        messages = [{"role": "system", "content": "Sys."}]
        for i in range(20):
            messages += [{"role": "user", "content": f"question {i} " * 5},
                         {"role": "assistant", "content": f"answer {i} " * 5}]
        messages.append({"role": "user", "content": "last"})
        ids, dropped = build_prompt_ids(messages, "conversation", TOKENIZER, 100)
        self.assertLessEqual(len(ids), 100)
        self.assertGreater(dropped, 0)
        self.assertEqual(dropped % 2, 0)  # whole turns
        text = TOKENIZER.decode(ids)
        self.assertTrue(text.startswith("<|system|>\nSys.\n<|user|>\n"))
        self.assertTrue(text.endswith("<|user|>\nlast\n<|assistant|>\n"))

    def test_models_endpoint_and_errors(self):
        client, http = _client(ScriptedModel("x"))
        self.assertEqual([m.id for m in client.models.list()], ["test-model"])
        self.assertEqual(http.get("/v1/models/other").status_code, 404)
        self.assertEqual(http.get("/health").json(), {"status": "ok"})
        r = http.get("/v1/unknown")
        self.assertEqual(r.status_code, 404)
        self.assertIn("message", r.json()["error"])

        with self.assertRaises(BadRequestError):  # last message not from the user
            client.chat.completions.create(model="m", messages=[
                {"role": "assistant", "content": "hi"}])
        r = http.post("/v1/chat/completions", json={"model": "m", "messages": []})
        self.assertEqual(r.status_code, 400)
        self.assertIn("messages", r.json()["error"]["message"])
        r = http.post("/v1/chat/completions", json={
            "model": "m", "messages": [{"role": "user", "content": "x"}], "temperature": 5})
        self.assertEqual(r.status_code, 400)

    def test_text_parts_and_instruct_mode(self):
        seen = []

        class Recording(ScriptedModel):
            def forward(self, idx):
                seen.append(idx[0].tolist())
                return super().forward(idx)

        client, _ = _client(Recording("42"), mode="instruct", context_length=256)
        response = client.chat.completions.create(model="m", messages=[
            {"role": "user", "content": "ignored earlier message"},
            {"role": "user", "content": [{"type": "text", "text": "What is 6*7?"}]}])
        self.assertEqual(response.choices[0].message.content, "42")
        prompt = TOKENIZER.decode(seen[0])
        self.assertIn("### Instruction:\nWhat is 6*7?", prompt)
        self.assertNotIn("ignored", prompt)
        self.assertTrue(prompt.endswith("### Response:\n"))

    def test_top_p_sampling(self):
        logits = torch.tensor([[3.0, 2.0, 1.0, 0.0]])  # probs ≈ .64 .24 .09 .03
        picks = {sample_next_token(logits, top_p=0.5).item() for _ in range(50)}
        self.assertEqual(picks, {0})
        picks = {sample_next_token(logits, top_p=0.8).item() for _ in range(200)}
        self.assertEqual(picks, {0, 1})

    def test_real_model_end_to_end(self):
        torch.manual_seed(0)
        cfg = {"vocab_size": VOCAB, "context_length": 64, "emb_dim": 32, "n_layers": 4,
               "n_heads": 4, "temperature": 1.0, "drop_rate": 0.0, "qkv_bias": False,
               "norm": "rmsnorm", "ffn": "relu2", "pos_encoding": "rope_nope",
               "sliding_window": 16, "global_every": 4, "rope_theta": 10_000.0}
        model = SupremeGPTModel(cfg).eval()
        generator = Generator(model, cfg, TOKENIZER, "conversation", "jensen-test")
        client = OpenAI(base_url="http://testserver/v1", api_key="x",
                        http_client=TestClient(create_app(generator)))
        a = client.chat.completions.create(model="m", messages=[{"role": "user", "content": "Hi"}],
                                           max_tokens=8, seed=1, temperature=0.7)
        b = client.chat.completions.create(model="m", messages=[{"role": "user", "content": "Hi"}],
                                           max_tokens=8, seed=1, temperature=0.7)
        self.assertEqual(a.choices[0].message.content, b.choices[0].message.content)
        self.assertLessEqual(a.usage.completion_tokens, 8)


if __name__ == "__main__":
    unittest.main()
