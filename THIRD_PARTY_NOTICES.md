# Third-party notices

This repository includes code adapted from the projects below. Their notices and licenses apply to the
corresponding parts of the code.

## HIGL

Source: https://github.com/junsu-kim97/HIGL (Landmark-Guided Subgoal Generation in Hierarchical Reinforcement
Learning, NeurIPS 2021), which builds on [HRAC](https://github.com/trzhang0116/HRAC) and
[Map-planner](https://github.com/FangchenLiu/map_planner).

Adapted in this repository: the environments (`envs/`, `goal_env/`), the landmark planner (`planner/`), the
hierarchical framework and baselines (`hidi/higl.py`), the networks of `hidi/models.py` other than
`ManagerActorDM`, the replay buffers and training utilities (`hidi/utils.py`), the training loop
(`hidi/train.py`) and the command-line interface (`main.py`).

```
MIT License

Copyright (c) 2021 Junsu Kim

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Diffusion-QL

Source: https://github.com/Zhendong-Wang/Diffusion-Policies-for-Offline-RL (Diffusion Policies as an Expressive
Policy Class for Offline Reinforcement Learning, ICLR 2023).

Adapted in this repository: `agents/diffusion.py`, `agents/helpers.py`, `agents/model.py` and `utils/utils.py`.
`agents/diffusion.py` and `agents/model.py` were modified to condition the noise-prediction network and the
sampling on the goal in addition to the state.

```
Copyright 2022 Twitter, Inc and Zhendong Wang.
SPDX-License-Identifier: Apache-2.0
```

Licensed under the Apache License, Version 2.0; the full text is in `licenses/APACHE-2.0.txt`.
