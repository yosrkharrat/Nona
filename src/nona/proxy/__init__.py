"""The OpenAI-compatible proxy: FastAPI app, upstream client, error shape (02 §1, 03 §2).

It sits above `nona.core`, which never imports it. The NER model is not imported here:
`nona.models` loads it and the app receives a ready `Nona`.
"""
