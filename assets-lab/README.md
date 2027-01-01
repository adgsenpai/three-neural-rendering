# Can a game asset keep the neural look with the network switched off?

**Partly. The colour and tone can be baked. The fine detail that makes the live picture look more real mostly cannot.**

We photographed two objects from 64 sides under three lights, ran every picture through the community OpenDLSS-NR network, and wrote what the pictures agreed on back into the colour texture. Then we drew the objects with the network off, from 12 new camera positions and under a fourth light that the bake never saw.

![Original, baked, baked with copied grain, live network](results/springbok-grain.jpg)

## Result

Higher PSNR means closer to the live network. "Recovered" is the share of the squared difference between the original and the live network that the new texture removes: 1 is a perfect copy, 0 is no better than the original, below 0 is worse. "Fine" counts only detail a few pixels wide. All numbers are from the 12 test views, on the object only.

| Springbok | PSNR, all lights | Recovered, all lights | Recovered, new light | Fine recovered |
|---|---|---|---|---|
| Original texture | 27.9 dB | 0 | 0 | 0 |
| One fixed colour multiplier, no texture work | 33.3 dB | 0.71 | 0.76 | -0.28 |
| Baked under one light only | 35.5 dB | 0.83 | 0.80 | -0.07 |
| Plain average of all views and lights | 37.3 dB | 0.88 | 0.87 | 0.08 |
| **Robust bake** | **36.8 dB** | **0.87** | **0.86** | **0.02** |
| Robust bake + tilted normals | 37.3 dB | 0.88 | 0.81 | -0.20 |
| Robust bake + grain copied from one view | 36.7 dB | 0.87 | 0.85 | -0.12 |

| Boulder | PSNR, all lights | Recovered, all lights | Recovered, new light | Fine recovered |
|---|---|---|---|---|
| Original texture | 29.1 dB | 0 | 0 | 0 |
| One fixed colour multiplier, no texture work | 35.7 dB | 0.78 | 0.88 | -0.18 |
| Baked under one light only | 39.6 dB | 0.91 | 0.90 | 0.09 |
| Plain average of all views and lights | 40.5 dB | 0.93 | 0.91 | 0.22 |
| **Robust bake** | **40.5 dB** | **0.93** | **0.92** | **0.21** |
| Robust bake + tilted normals | 40.6 dB | 0.93 | 0.88 | 0.14 |
| Robust bake + grain copied from one view | 39.8 dB | 0.92 | 0.90 | 0.00 |

What this means:

- **Most of the gain is simple.** One colour multiplier already gets 0.71 and 0.78. An artist could do that with a slider. The texture adds the rest.
- **The network does not paint the same detail twice.** We compared its fine grain on the same patch of surface in pairs of views. The correlation was 0.20 on the springbok and 0.44 on the boulder. Even the same view, run twice with a different number of passes, only gives 0.58 and 0.77. Averaging the views wipes that detail out.
- **Copying the grain from one view** did not bring the detail back by these measures, and the picture hardly changes.
- **Our robust averaging did not beat a plain average.** It was slightly worse on the springbok and equal on the boulder.
- **Three lights beat one** on both objects. The gap is small.
- **Tilting the surface normals overfits.** It helps under the three known lights and hurts under the new one. We do not recommend it in this form.

The "look" here is modest to begin with. At this size the live network darkens and warms the object, adds contrast and adds some grain. Neither object turns into a photograph, live or baked.

![Three test views](results/springbok-views.jpg)
![Boulder, three test views](results/namaqualand_boulder_04-views.jpg)

## Are highlights or shadows baked in?

We see none when the light turns. Top row original, middle baked, bottom live. The fourth light was never used for baking.

![Turning the light](results/springbok-light.jpg)

Two things keep them out. First, we draw each view once more with a black texture, which leaves only the shine, and subtract it. Second, we divide the picture after by the picture before, so the known light cancels and only the change in surface colour stays. On each patch of texture we then split the strength of the change (energy of its logarithm):

| | Same everywhere | Fixed to the surface | Changes with light | Changes with view |
|---|---|---|---|---|
| Springbok | 44% | 50% | 2% | 5% |
| Boulder | 93% | 3% | 1% | 3% |

The last two columns are left out of the texture. They look small because broad colour dominates the sum. They hold the contrast around shadow edges and much of the fine grain, which is what the eye notices.

![Texture maps](results/springbok-textures.jpg)

There are faults. 7% of the springbok texture and 20% of the boulder texture had too few good views, for example the underside. Those areas borrow the nearest good value, and a few blotches are visible in the map.

## Which version of the network output?

The tables use the change as our film applies it: most of the broad exposure shift removed and the colour shift reduced. The network's full output is much darker. Baking that recovers 0.97 to 0.98, but 0.95 to 0.97 of it is again one multiplier, so the object just becomes too dark for its scene ([picture](results/springbok-full-output.jpg)). Exposure belongs in the camera settings, not in a texture.

## Limits

- Two objects, one scene, 512 x 512 pictures, 1K change laid over the original 2K colour map.
- Only colour and a normal tilt were tried. Roughness was not fitted.
- "Close to the live network" is not the same as "photorealistic". We did not ask people which picture looks more real.
- The live target has block-shaped errors near the picture border. They fall mostly on the background, which is not scored.

## What would make it better

1. Ask the network for the same detail every time: start each view from the texture baked so far and repeat, so that later views see the earlier detail.
2. Align the views before averaging, as the SIGGRAPH 2026 paper below does with a deformation grid and an uncertainty map.
3. Capture closer, so one texel covers several pixels, then bake at 4K.
4. Keep a cheap live step for what depends on light: a tone curve and a little contrast.

## Run it again

You need Linux, Chrome, an NVIDIA GPU, Node 22, Python 3 with NumPy, SciPy and Pillow, and your own lawful copy of the network weights. The weights are not in this repository. Set `NR_LAB` to a folder prepared as in the [main README](../README.md): it must hold `weights/`, `upstream/`, `hot.js`, `projections.js` and `node_modules/`. We used an earlier local build of the two kernel files; the newer ones here were not tested in this lab.

```bash
cd assets-lab
NR_LAB=/path/to/lab bash all.sh springbok               # about 10 minutes, about 4 GB in work/
NR_LAB=/path/to/lab bash all.sh namaqualand_boulder_04
bash all.sh springbok bake                              # bake and compare again, without new captures
```

`page.js` draws the pictures, `neural.js` feeds the network, `run.mjs` drives Chrome, `bake.py` makes the textures and `compare.py` makes the tables and pictures. All numbers are in [`results/`](results). In the JSON, `follows_sun_1` is the correlation between the change and the first light. It was inconclusive, so we draw nothing from it.

## Related work

- Taejoon Kim, Seung-Uk Yoon, Seong-Jae Lim, Bon-Woo Hwang, Kinam Kim, Seung Wook Lee. [Robust In-Engine Texture Optimization from Inconsistent Generative Targets](https://doi.org/10.1145/3799902.3811170). SIGGRAPH 2026 Conference Papers. Fits a texture to pictures that disagree, with a deformation grid and an uncertainty map. ([ETRI page](https://ksp.etri.re.kr/ksp/article/read?id=72986))
- Hui Shan, Ming Li, Haitao Yang, Kai Zheng, Sizhe Zheng, Yanwei Fu, Xiangru Huang. [NI-Tex: Non-isometric Image-based Garment Texture Generation](https://arxiv.org/abs/2511.18765). CVPR 2026. Uses predicted uncertainty to choose and weight the views it bakes.
- Stephan R. Richter, Hassan Abu AlHaija, Vladlen Koltun. [Enhancing Photorealism Enhancement](https://arxiv.org/abs/2105.04619). 2021. A network that makes game pictures more realistic on screen, with help from the game's own buffers.
- Sai Raj Kishore Perla, Hao Zhang, Ali Mahdavi-Amiri. [Advances in Neural 3D Mesh Texturing: A Survey](https://arxiv.org/abs/2606.00137). 2026.

We read the abstracts of these, not the full papers, and did not reproduce their methods.

## Credits

Boulder 04, ground texture and sky: [Poly Haven, Namaqualand collection](https://polyhaven.com/collections/namaqualand), CC0. Springbok: [Mint](https://mint.gg/free-3d-models/springbok), CC0. Network: [OpenDLSS-NR](https://github.com/maanHimself/OpenDLSS-NR) through [three-dlss-nr](https://github.com/bhouston/three-dlss-nr), community projects that are not NVIDIA products.
