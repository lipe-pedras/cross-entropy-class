# Cross-Entropy — Manim explainer

An interactive Manim (OpenGL) animation that explains cross-entropy through a neural
network: a feed-forward, a (deliberately wrong) cat classification, backpropagation,
and the cross-entropy loss itself.

All animation logic lives in [`nn_scene.py`](nn_scene.py), built around one reusable
`NeuralNetworkMobject` plus shared helpers (`build_network`, `show_network`,
`feed_forward`, `back_propagate`, `derivative_labels`, `cross_entropy_formulas`).

## Setup

```bash
source ~/.venvs/manim/bin/activate     # Manim CE 0.20.1 already installed here
# or, fresh:  python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```

## Run (interactive OpenGL window)

```bash
manim --renderer=opengl --enable_gui -p nn_scene.py FullStoryScene
```

`-p` opens a live OpenGL preview you can pan/zoom. Swap `FullStoryScene` for any
individual scene below.

## Scenes

| Scene | What it shows |
|-------|---------------|
| `NetworkIntroScene`     | Builds a `[5,4,4,1]` network and runs a feed-forward (per-layer `Indicate`). |
| `CatClassificationScene`| Cat image as input; feed-forward converges the output to `0.2` (wrong). |
| `BackpropScene`         | Removes the cat, centralizes the net, propagates the error backward with a `Wiggle` "punishment" per layer, and labels each `∂L/∂Wᵢ`. |
| `CrossEntropyScene`     | Sweeps everything away and reveals the cross-entropy loss formula. |
| `FullStoryScene`        | The whole narrative end-to-end (feed-forward → `0.2` → loss `≈1.61` → backprop). |

## Plain video file (no GUI)

```bash
manim -ql --renderer=cairo nn_scene.py FullStoryScene
```
