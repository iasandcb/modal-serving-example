# modal-serving-example

Examples of serving models on [Modal](https://modal.com), including a vLLM-based
OpenAI-compatible inference server ([vllm_inference.py](vllm_inference.py)).

## Setup

Install dependencies with [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

Authenticate the Modal CLI (one-time, per machine):

```bash
uv run modal setup
```

The vLLM server requires an API key secret. Create it in your Modal workspace
before deploying:

```bash
uv run modal secret create vllm-api-key VLLM_API_KEY=<your-chosen-key>
```

## Deploy

Deploy the vLLM inference server:

```bash
uv run modal deploy vllm_inference.py
```

This stands up a long-lived app (`example-vllm-inference`) with a public HTTPS
endpoint serving an OpenAI-compatible API, authenticated with the
`VLLM_API_KEY` you configured above.

To tear down the deployed app:

```bash
uv run modal app stop example-vllm-inference
```

## Other examples

- [get_started.py](get_started.py) — minimal Modal function example. Run it directly without deploying:

  ```bash
  uv run modal run get_started.py
  ```
</content>
