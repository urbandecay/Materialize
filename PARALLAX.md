# Surface relief in Materialize

## Using it

1. Import or generate a height map. Add a matching normal map for lighting. Choose **Show Full Material**.
2. Set **Displacement** to zero for a direct comparison. Its original range is 0–2 and default is 0.5. It moves tessellated vertices. Changing it remains independent of parallax.
3. Raise **Parallax (0–1)** from zero to about 0.25. This selects POM when starting from Off. Choose another **Parallax Algorithm** at any time. Off keeps existing material lighting and any geometric displacement. Zero bypasses the effect even with an algorithm selected.
4. Start with adaptive POM and 24–32 maximum march samples. It requires only the existing height texture. Try contact refinement with 5–8 fine steps for visible layer transitions. Choose the shell when the outline matters. Turn off **Adaptive samples** to compare fixed budgets. Basic always samples one height. The maximum applies to traversal, with initial, crossing and refinement reads additional.
5. For either cone mode, wait for **Cone ready**. While generating or unavailable the preview keeps the original material and displacement. Select **Include cone in Export All Maps** in this panel, then use **Export All Maps**. The checkbox is a session option. Choose PNG for lossless height data. Re-encoding height as JPEG or reducing its bit depth can invalidate a corresponding bound.
6. Save the project to keep the mode, strength, sample limit, refinement and adaptive setting. Both MTZ and MATPROJ work. Reopen Full Material after loading a legacy project if it opens on a map.

The old XML/JSON key `Parallax` still controls displacement. Old files get `ReliefMode=off` and zero `ReliefStrength`. Unknown identifiers resolve to Off. Other keys are `ReliefSamples` (8–128), `ReliefRefinement` (1–16) and `ReliefAdaptive` (0–1). Relief depth in mesh units is 0.5 × strength / max(1, tiling X). A plane is 10 units wide before aspect scaling. Displacement still uses its original value divided by tiling X. Both sample the same height, so using both can exaggerate relief. For mixed use, keep parallax small. Neither setting bakes a mesh into a texture export.

## Source audit and changes

| Location | Role |
|---|---|
| `src/main.cpp`, `src/window.cpp` (`showFullMaterial`, `updateRenderSettings`, `exportAll`), `src/window.h` | Qt 6 desktop app, controls, enabled states and export selection. |
| `src/material.h`, `src/project.cpp` (`previewFields`, `legacyProject`, `writeLegacyProject`, `readProject`, `writeProject`), `src/project.h` | Stable string identifiers and numeric bounds. Export planning and transactional writes include optional PNG and JSON. |
| `src/material.cpp:3594` and `:3655`, `src/height_compute.cpp`, `src/normal_height.cpp` | Existing tool processing, missing-map generation and height preparation. The cone input is the final preview height image. There is no extra mandatory tool pass. |
| `src/preview.cpp`, `src/preview.h` | Schedule cone generation on relevant changes, debounce for 180 ms, cancel obsolete work and attach only current results to the frame snapshot. |
| `src/preview_renderer.h`, `src/preview_renderer.cpp` (`renderFrame`, `renderSoftware`), `src/preview_gl.h` | Pass the implicitly shared cone image into the render thread. The native CPU fallback keeps normal mapping and the original displacement path in `src/preview_geometry.cpp:637–655,952`. |
| `src/gl_runtime.cpp` (`EglContext::open`, `compileProgram`), `assets/materialize.qrc`, `CMakeLists.txt` | EGL desktop OpenGL 4.3, runtime GLSL 430 core, Qt resources, compute source and optional test executable. No extra engine or runtime library. |
| `src/preview_gl.cpp` (`UploadedMap::bind`, `uploadMaps`, `createSurfaceProgram`, `drawMesh`, `drawFrame`) | Existing repeat-wrapped 2D textures and cube environment, material uniforms, cached shader programs. Reuse texture unit 7 for a cone in material view. No additional sampler unit required. |
| `assets/shaders/surface.vert`, `surface.tesc`, `surface.tese` | Mesh attributes, view-dependent tessellation, patch culling and geometric height displacement. Only the evaluation stage changed. The shell expands the tessellated surface and the host includes the extra depth in culling. |
| `assets/shaders/common.glsl`, `material.frag`, `relief.glsl` | Existing depth and sampling conventions, tangent basis, top projection, environment lighting and new ray intersections. Explicit pre-trace gradients for final material reads, level zero for height tracing. |
| `src/cone.h`, `src/cone.cpp`, `assets/shaders/cone.comp` | Worker EGL context, linear height, periodic block maxima, conservative bounds, memory cache, export metadata. |
| `Tests/relief.cpp` | Production renderer integration tests, image comparisons, depth checks, UI checks and OpenGL timer instrumentation confined to the test executable. |

Both the original general and default-property material programs remain available when relief is off. Active modes use a cached uniform-selected program and the shell uses a separate depth-writing variant. The frame, texture editor, missing height and zero strength bypass relief. The live GPU tile bake suppresses it until the bake is applied. Normal, albedo, metallic, smoothness, occlusion and edge use the hit coordinates. The material shader retains the existing normal green convention and color transforms. The per-pixel surface uses environment lighting. There is no implemented relief self-shadow pass.

The renderer chooses hardware GL when available. `MATERIALIZE_RENDERER=software` selects the native CPU renderer. `MATERIALIZE_RENDERER=opengl` permits software OpenGL after the hardware search. Software OpenGL executes GLSL, while the native CPU renderer reports relief unavailable. CPU compositing after GL scene rendering still retains relief.

## Intersection and preprocessing

The chart differential projects a local camera ray into tiled texture coordinates, including mirrored UVs. Invalid charts suppress translation. Grazing UV travel is bounded. Adaptive sampling lowers the march count for frontal or small projected details. It does not switch algorithms. A mixed top/side region uses the dominant chart for the hit and offsets both projections before the existing blend.

| Mode | Intersection |
|---|---|
| Basic | One depth-based offset. |
| Steep | First crossed depth layer. |
| POM | Interpolation between the last above and first below samples. |
| Contact | A second, finer linear search within that interval. |
| Relief | Bisection of the interval. |
| Relaxed cone | Directional outward-descent candidates, cone steps, binary refinement after crossing. |
| Robust cone | Conservative all-height bounds, periodic 3×3 minimum before bilinear filtering, next-cell minimum step, bracketed secant refinement. |
| Silhouette | Expanded proxy, per-pixel shape and height intersection, discard misses and write hit depth to both GL depth and HDR reciprocal depth. |

The cone generator works in normalized tiled UV distance per normalized height rise. Each texel starts with a unit cap. A sequence of sliding square maxima bounds successively larger periodic rings, including odd dimensions. Each block uses its nearest possible distance divided by its largest positive rise. This can narrow cones compared with exhaustive pair testing. The relaxed path excludes monotonically rising outward cells per quadrant. The robust path includes every higher candidate and erodes the result over a wrapped 3×3 neighborhood. These are separate maps. The shader traverses using ratio × remaining gap / (UV ray length + ratio) for a unit-depth ray. The robust path also enforces progress to the next bilinear cell boundary. The algorithms are bounded approximations under finite sampling. Exhausting the budget returns the last traced position.

The worker uses two RGBA16 maximum textures, one R16 height and two R32F fields, about 26 bytes per texel excluding driver overhead. At 4096² that is about 416 MiB of transient GPU storage. There is one worker readback on a miss for caching, context transfer and export. A completed map costs 2 bytes per texel plus host row alignment, about 32 MiB at 4096² per copy. The preview uploads it as GL_R16 only when needed. The SHA-256 key covers generator version, repeat behavior, red-channel convention, algorithm, dimensions and the actual normalized 16-bit samples without row padding. Strength, tiling, camera, lights and quality do not change the data. A mutex protects the process-wide 128 MiB LRU. There is no persistent disk cache. Cancelled dispatches already submitted may finish, but their results are ignored.

Optional files use `<stem>_cone_relaxed.png` or `<stem>_cone_robust.png` and matching JSON. Read as linear R16 UNORM, repeat both axes, bilinear at level 0. Do not generate averaged mipmaps or apply gamma. The stored value is rounded down and capped at 1. White height is high and ray depth is one minus red. Apply the physical scale to ray travel at runtime. Cache files are never required to reopen a project.

## Provenance

The new shaders were independently written. No upstream shader text, engine code or art was incorporated. Existing GPL-3.0-only licensing stays in place.

- [O3DE ParallaxMapping.azsli](https://github.com/o3de/o3de/blob/development/Gems/Atom/Feature/Common/Assets/ShaderLib/Atom/Features/ParallaxMapping.azsli) carries an Apache-2.0 OR MIT notice. The five conventional modes follow the intersection methods with GLSL sampling and Materialize coordinates. The AZSL bindings, optional shadows and ordinary pixel depth offset were omitted.
- [Get Relief!](https://github.com/Ryan-DowlingSoka/ReliefMapping/blob/888bc21f3f2de473302a3c8dfc3af22905c19cfb/Shaders/reliefmapping.ush) is a reference for relaxed traversal and refinement. Its repository identifies MIT, Ryan DowlingSoka. [GPU Gems 3, chapter 18](https://developer.nvidia.com/gpugems/gpugems3/part-iii-rendering/chapter-18-relaxed-cone-stepping-relief-mapping) describes relaxed cones. No NVIDIA listings or Unreal dependencies were imported.
- [Bán, Valasek, Bálint and Vad, Robust Cone Step Mapping, 2024](https://diglib.eg.org/items/72110813-71ae-4cb3-b438-c9b0f7fc5b7f), algorithms 1 and 2 and the bilinear filtering correction, informed the independent math. The sliding block bounds are a local conservative acceleration. The [research repository](https://github.com/Bundas102/robust-cone-map/tree/2dbc39b202973148ccd443459954095b1b9e17bf) contains root-level Conemap.cs.slang, FindIntersection.slang, Parallax.ps.slang and Refinement.slang. No repository-wide permission was established. No Slang or Falcor code was taken. A limited title-based patent search identified no specific restriction and is not a freedom-to-operate opinion.
- [Apate shell.glsl](https://github.com/owenyuwono/apate/blob/ae62cac4ad8a27209c84dedad86b55afad27170a/src/shell.glsl) and its shape shaders illustrate analytic shells. The repository identifies MIT for code. This implementation expands Materialize’s own geometry and traces a local proxy. No Three.js or external assets.
- [LearnOpenGL’s sample license](https://github.com/JoeyDeVries/LearnOpenGL/blob/master/LICENSE.md) defaults to CC BY-NC 4.0. [The comparison gist](https://gist.github.com/network-dev/3d235a45cb5bb1cefebf7521253c0ce0) displays an MIT notice for Florian Dreschel. Neither supplied code.

## Reproducing the checks

From the repository root, with the dependencies listed in README installed, run

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target materialize relief_test -j4
QT_QPA_PLATFORM=offscreen MATERIALIZE_RENDERER=opengl build/relief_test
```

The Linux test target uses GNU-compatible linker wrapping for GL timings. Pass the optional first argument as a pre-change baseline PNG and the second as an existing screenshot directory. This run used `build/relief-results/baseline.png` and `build/relief-results`. The directory is local build output. Files use pattern-angle-mode indices starting at zero. Shape indices follow `View` in `src/preview_geometry.h`. The reference is the bundled MTZ at 360×270, rotation (0.6, 0.2) radians, post-processing disabled. The baseline and Off PNG share SHA-256 `ed121acf0699474a9c9d26431baa44e08d33b9341549fab79532ef6df13038d1`.

The comparison uses a 360×270 plane with 2×2 tiling, camera centered at distance 14, frontal and 1.25 radian yaw, the Buildings environment, displacement zero, parallax 0.6, 24 march samples, 6 refinement steps, adaptive quality disabled, no shadows or post-processing. Five 256² synthetic height patterns cover staggered brick, uneven stone-like waves, engraved lines, narrow ridges and a smooth gradient. Their normals come from the application's normal tool. Each combination gets one warm-up and three measured frames, 30 timed frames per mode. GL_TIME_ELAPSED measures from the scene color clear through resolve. Wall time covers the synchronous render including readback. FPS is 1000 divided by mean wall milliseconds. These are software OpenGL measurements on Mesa llvmpipe (LLVM 20.1.2, 256 bits), not physical GPU benchmarks or desktop refresh rates.

| Tested mode | GL ms | Wall ms | FPS |
|---|---:|---:|---:|
| Off | 8.40 | 13.15 | 76.1 |
| Basic | 11.48 | 16.17 | 61.8 |
| Steep | 14.65 | 19.23 | 52.0 |
| POM | 14.02 | 18.48 | 54.1 |
| Contact | 15.31 | 19.86 | 50.4 |
| Relief | 16.50 | 21.58 | 46.3 |
| Relaxed cone | 15.65 | 20.36 | 49.1 |
| Robust cone | 13.82 | 18.64 | 53.6 |
| Silhouette | 16.68 | 21.71 | 46.1 |

At 256² each cone used 131,072 bytes in the host image. Relaxed generation took 240–260 ms and robust generation 248–254 ms including context creation, shader setup and readback. The robust brick map had already been exported and was retrieved in 1 ms. Small differences between POM and robust are within likely run-to-run variation. POM avoids the generation cost and extra texture, so it is the recommended starting point. Hardware profiling should use the target viewport size and actual materials before increasing budgets or making cones the default.

### Verification results

Release builds of both targets passed. The integration executable exited 0. The offscreen Qt test exercised the strength control, automatic POM choice, all nine selector entries, superseded cone jobs and retention through lighting, strength and view changes. The CPU test forced the native renderer and confirmed identical images with relief enabled and disabled. The OpenGL run checked Off, zero strength, independent and combined displacement, distinct images for every mode on all four meshes, adaptive HDR movement, both project formats, generated textures, lossless cone PNG, metadata, a 17×11 seam, content reuse and size/edit invalidation. The native file chooser and physical desktop were not automated.

At 320×240 the sphere depth test found 2,163 pixels of new silhouette coverage and 10,516 nearer surface pixels. No original surface pixel moved behind the baseline beyond the test tolerance of 0.0001 reciprocal depth. POM preserved every baseline depth. The test uses a separate HDR scene readback for this comparison.

### Limits and artifact checks

- Repeated static renders matched at each test point. Visual checks included brick seams, engraved lines and grazing ridges. Narrow features can alias or be skipped, especially at grazing incidence and low budgets. Level-zero tracing preserves thin peaks but can shimmer under minification. A complete continuous orbit and hardware temporal stability study remains outstanding.
- The shell is tailored to the four shipped meshes. Sphere curvature is radial, cylinder and cube use local distance approximations, and the open plane is clipped to its chart. Side coverage expansion on the plane is limited to the undisplaced base. Rounded edges, UV seams, transitions to top projection and large simultaneous displacements can give discontinuities. The shell does not reconstruct arbitrary closed geometry. Camera autofocus still uses the existing geometric estimate.
- No physical graphics device was available for validation. Large full-screen views, high-resolution cone workspaces, repeated GPU texture fetches, divergence and GL-to-host readback can dominate. Cache pressure can evict prior maps and simultaneous exports can allocate another workspace. The current application previews one material at a time. Unsupported compute or allocation errors leave cone relief disabled with status.
