# walk_fit

[日本語](README.ja.md)

**Give it an MMD or VRM model, and it makes a walk that fits that body, without sliding feet.**

- MMD models (`.pmx` / `.pmd`) → a `.vmd` motion you can load as is
- `.vrm` / `.glb` → a `.glb` with a walk animation inside
- Optionally, an `.mp4` that shows the calculation at work

![The video](sample/video.gif)

When you load someone else's motion onto a model with different leg lengths, the feet slide on the floor or sink into it. This code keeps each planted foot fixed to the floor and searches for the walk closest to a reference. No AI is involved; it takes a few seconds of arithmetic.

Messages are in English, or in Japanese on a Japanese computer. Code comments are in Japanese.

## How to use it

### The easy way (Windows)

1. Install [Python](https://www.python.org/downloads/). Tick "Add python.exe to PATH" in the installer.
2. On this page, choose Code → Download ZIP, and unpack it.
3. Drop your model file onto `drop_model_here.bat`.

If any packages are missing, it asks before installing them. Press Enter to accept.

You get `yourmodel_walk.vmd` in the model's folder. Load the model in MMD and drop the file onto it.

To get the video as well, drop the model onto `drop_model_here_video.bat` instead. A model with about 30,000 triangles took about two minutes. Models with over a million can take more than ten, and fine parts such as fingertips may look rough.

### From the command line

```
python walk.py model.pmx            # → model_walk.vmd
python walk.py model.vrm            # → model_walk.glb
python walk.py model.pmx --video    # → also makes the video
```

No model at hand? Try the included figure, `sample/dummy.glb`.

| Option | What it changes |
|---|---|
| `--cycles 20` | Length. One cycle is two steps |
| `--in-place` | MMD only: walk on the spot |
| `--travel` | glb / VRM only: move forward |
| `--stride 0.9` | Distance per cycle, in meters |
| `--period 1.3` | Seconds per cycle. Larger is slower |
| `--ref ref.json` | Use your own reference motion (see below) |
| `--lang ja` | Make the video in Japanese instead of English |
| `--credit "name"` | Add the model author's name or yours at the bottom right of the video |

### With an AI assistant

An assistant that can run commands on your computer, such as Claude Code or Codex, can do it from a link to this page:

> Use this repository to make a walking .vmd for `C:\models\model.pmx`

## Models that work

- Humanoid models with a skinned mesh, standing straight with the soles on the floor
- MMD models need the センター (center) bone and leg IK
- `.vrm` / `.glb` models can have any bone names. The code starts from the vertices that touch the floor and follows the bones up to the knee and hip

**Check your model's terms of use.** If they forbid use outside MMD, do not make the video (`--video`): this code draws it itself, without MMD.

## What was tested

Each exported file was read back, and the movement of the sole vertices was measured.

| Models | Slip of a planted foot (largest per frame) | Sink into the floor (largest) |
|---|---|---|
| 9 MMD models, one in platform shoes (30 fps) | 1.0 mm | 1.6 mm |
| 3 VRM / glb models (60 fps) | 1.9 mm | 1.0 mm |

- One model was also played back in MMD itself (v9.32). While the foot was flat, it moved no more than ±0.5 mm vertically or horizontally.
- The calculation was also run on 11 body shapes, from an 80 cm chibi to 190 cm, with large feet, small feet and heels. Planted feet slipped 3 mm or less in every case.

## What it cannot do

- It only walks straight on a flat floor. No running, stairs or turning.
- It solves only the legs and hip height. The arms just swing opposite to the legs. In MMD, the hips and chest also twist slightly.
- It does not animate hair or clothes. In MMD, the model's own physics moves them.
- On bodies with high ankles and short feet, a slight hitch remains in the knee. A shorter `--stride` reduces it.

## How it works

It finds the walk that minimizes J with nonlinear least squares (SciPy's `least_squares`):

```
J = Σ |foot - floor|² / ε²  +  Σ |angle - reference|² / σ²  +  Σ |angular speed - reference|² / ν²
```

| Term | Meaning | Tolerance |
|---|---|---|
| foot and floor | a planted foot does not move | ε = 0.04% of leg length |
| angle | stay close to the reference | σ = 3 deg |
| angular speed | no sudden knee bends | ν = 50 deg/s |

If a swinging foot touches the floor, that amount is added to the first term. A smaller tolerance makes a term stricter; edit `Weights` in `walk_fit.py`.

There are three angle curves: thigh, knee and foot. Each is described by 26 numbers (a periodic B-spline). With four more for hip height and foot placement, 82 numbers are solved.

**Does it always reach the same answer?** That is not guaranteed. On four bodies, starting from random angles within ±30 deg, all 64 runs reached the same answer. Within ±90 deg, 62 of 64 did; within ±180 deg, 51 of 64. Normally it starts from the copied reference. The video starts from a deliberately crude walk so that the difference is visible.

### Files

| File | Role |
|---|---|
| `walk.py` | Entry point |
| `walk_fit.py` | The calculation. Start reading at `residuals` |
| `walk_on_mmd.py` | Reads `.pmx` / `.pmd`, writes `.vmd` |
| `walk_on_glb.py` | Reads and writes `.glb` / `.vrm`, and finds the legs |
| `walk_video.py`, `actor.py` | Draw the video, without a GPU |
| `bvh_reference.py` | Makes a reference from your own `.bvh` |
| `common.py` | Sets the number of threads and the language of the messages |

### Using your own motion as the reference

Use a `.bvh` of someone walking straight.

```
python bvh_reference.py walk.bvh --out ref.json
python walk.py model.pmx --ref ref.json
```

## Data

The built-in reference (`DEFAULT_REF` in `walk_fit.py`) is a hand-placed curve with the rough shape of an ordinary walk. It contains no measured human data.

If you use your own `.bvh`, check its license. A walk made from a non-commercial recording cannot be used commercially.

## Related papers

- Gleicher 1998, "Retargetting Motion to New Characters": moves human motion to characters of other proportions while keeping constraints such as foot contact. https://graphics.cs.wisc.edu/Papers/1998/Gle98/
- Witkin & Kass 1988, "Spacetime Constraints": solves character motion as constrained optimization. https://www.ri.cmu.edu/publications/spacetime-constraints

This code is not an implementation of either paper.

## License

The code and the included figure `sample/dummy.glb` are under the [MIT License](LICENSE). You may use the walks you make freely, without credit, as long as you follow the terms of your model and reference motion.
