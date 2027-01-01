# Netwrck ExpressiveTTS

POST https://openpaths.io/v1/audio/speech with an OpenPaths bearer key
scoped to audio. **$0.02 per successful clip**. The model ID is
`netwrck/expressivetts`. This is for short English dialogue, not chapters.
[Compare voices and styles](https://netwrckstatic.netwrck.com/static/expressivetts/5090-round2/index.html).

```python
import base64
import os
from pathlib import Path
import requests

r = requests.post(
    "https://openpaths.io/v1/audio/speech",
    headers={"Authorization": "Bearer " + os.environ["OPENPATHS_API_KEY"]},
    json={
        "model": "netwrck/expressivetts",
        "voice": "serena",
        "style": "suspense",
        "input": "The castle woke before its queen.",
        "response_format": "wav",
    },
    timeout=100,
)
r.raise_for_status()
Path("line.wav").write_bytes(base64.b64decode(r.json()["audio"], validate=True))
```

* Input: one printable line, at most 14 words **and** 100 UTF-8 bytes. No
  inline tags. Split at natural pauses before calling. Each clip bills separately.
* Voice: `serena` (default) or `ryan`.
* Style: `story` (default), `happy`, `sad`, `panic`, `suspense`, `angry`,
  `wry`, `tender`, `serious`. Direction is not a guarantee of perceived emotion.
* Response: JSON containing base64 `audio`, `format` and `characters`. The WAV
  is mono, 44.1 kHz, 24-bit PCM. Non-streaming, normal speed.
* 400: correct the request. 402: check prepaid balance. 503: limited GPU
  capacity or generation failure. Back off and shorten persistent failures.
  A timed-out client does not guarantee cancellation; avoid blind retries.
