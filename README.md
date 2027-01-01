# ExpressiveTTS

[Netwrck](https://netwrck.com)'s open-source toolkit for directing synthetic voices.
A small adapter steers a compatible speech decoder across nine delivery styles.
Bring your own licensed decoder and codec; no model weights are included.

[Use the hosted API](API.md) · $0.02 per successful English clip, up to 14 words and 100 UTF-8 bytes.

## Listen

Two synthetic narrators, rendered as 44.1 kHz, 24-bit mono WAVs.

| Delivery | Voice | Sample |
| --- | --- | --- |
| Story | Serena | [On the morning the sea froze, my sister walked home.](examples/serena-story.wav?raw=true) |
| Story | Ryan | [The last train left at midnight. I was the only passenger.](examples/ryan-story.wav?raw=true) |
| Tender | Serena | [Stay a little longer. The stars can wait.](examples/serena-tender.wav?raw=true) |
| Suspense | Ryan | [Keep your voice down. Listen to the floorboards.](examples/ryan-suspense.wav?raw=true) |
| Happy | Serena | [You kept the ticket! I thought we lost it years ago.](examples/serena-happy.wav?raw=true) |
| Panic | Ryan | [Drop the rope! Get your hands off it, now!](examples/ryan-panic.wav?raw=true) |
| Wry | Serena | [Of course I trust you. I just counted the spoons.](examples/serena-wry.wav?raw=true) |
| Sad | Ryan | [I still buy two cups of coffee every Sunday.](examples/ryan-sad.wav?raw=true) |
| Angry | Serena | [You knew the whole time, and you let me go in there.](examples/serena-angry.wav?raw=true) |
| Serious | Ryan | [By sunrise, every boat must be clear of the harbor.](examples/ryan-serious.wav?raw=true) |

## Get started

[Compare original and Mojo voices](https://netwrckstatic.netwrck.com/static/expressivetts/5090-round2/index.html) · [Download all 24 WAVs](https://netwrckstatic.netwrck.com/static/expressivetts/5090-round2/voices.zip)

[Train an adapter](TRAINING.md) · Mojo: [CPU](MOJO.md) / [GPU](GPU.md) · [Blind listening](LISTENER.md) · [Results](PANEL.md)

The [MIT license](LICENSE) covers the code. The audio clips are synthetic demonstrations, not training data.
