# Materializer C++ — Displacement and selectable parallax rendering

## Objective

Extend the existing C++ Materializer fork with a selectable real-time parallax/relief rendering system. Preserve existing functionality. The existing control currently labeled **Parallax** is, according to the project owner, the displacement control. Rename that existing control to **Displacement** and introduce a separate **Parallax** strength slider and an **Algorithm** selector. Implement all eight algorithms listed below, subject to verified licensing. Do not silently substitute one algorithm for another.

This is an implementation task, not merely a research report. Inspect the actual repository, implement the changes, build and test them, and report the results. Do not assume a graphics API, shader language, UI toolkit, material format, or existing displacement technique until verified in the source.

## 1. Audit the existing application

Locate the C++ application, UI, 3D preview renderer, material generation pipeline, shader source, shader build system, texture upload and sampling code, material persistence, and export pipeline. Identify the actual graphics API (OpenGL, Vulkan, Direct3D, etc.) and shader language. Determine how the current control labeled Parallax works, including whether it actually changes mesh vertices, uses a height-map UV offset, or does something else. Record the relevant files and functions. Preserve the existing behavior when renaming it; if the owner's description conflicts with the implementation, report that explicitly rather than silently changing the technique. Identify existing normal maps, height maps, tangent frames, displacement controls, texture wrapping, and lighting.

Keep the application in C++. Per-pixel relief calculations belong in GPU shaders, not ordinary CPU C++ loops. Port reference shader algorithms to the application's native shader language and rendering conventions as needed. Do not introduce a second graphics engine, Unreal, Falcor, Three.js, or O3DE as a runtime dependency merely to obtain these algorithms.

## 2. UI and behavior

- Rename the existing **Parallax** control to **Displacement**, preserving its existing value, range, behavior, and compatibility with saved projects. Rename associated internal identifiers only where safe; provide migration for old serialized keys rather than breaking older projects.
- Add a new **Parallax** strength slider, independent of Displacement. Default new parallax strength to zero for old projects so existing appearances are preserved. Choose a sensible native range after inspecting material scale; display units or a clear normalized scale and allow zero to disable the effect.
- Add a **Parallax Algorithm** dropdown immediately next to or below the new slider. Include Off / Normal Mapping Only and all eight selectable modes below. Default to Off for migrated projects; choose a sensible default algorithm for new projects when parallax is enabled, such as POM, without forcing an effect on existing materials.
- Provide algorithm-appropriate settings, preferably in a collapsible advanced panel: sample count or quality, refinement count where applicable, optional self-shadowing where implemented, height scale, and adaptive distance/angle quality if appropriate. Disable irrelevant controls. Clearly show when a cone map is required, generating, ready, or unavailable. Do not represent an unsupported shadow or silhouette feature as supported.
- Switching algorithms must update the 3D preview immediately when the required resources are ready, without restarting the application. Only the selected relief algorithm should execute for a material in a draw; selecting Off or zero strength should skip unnecessary relief work. Avoid executing all eight paths and blending their results. Use shader variants, specialization, or a coherent uniform selection based on the existing renderer; cache compiled variants.
- Preserve normal mapping, lighting, material editing, texture generation and export, camera controls, and the original displacement behavior. If displacement and parallax can both be active, define their interaction to avoid accidental double-counting of relief; do not silently overwrite either value. Test their independence.
- Save the selected algorithm and appropriate parameters in project/material files. Use stable enum identifiers, defaults, validation, and backward-compatible loading.

### Proposed layout

```text
Surface Relief
  Displacement       [--------|-------]  existing value
  Parallax           [-----|----------]  new strength
  Parallax Algorithm [ Parallax Occlusion Mapping  v ]
  Advanced settings  [expand]
    Quality / Maximum samples
    Refinement steps (where applicable)
    Self-shadowing (where supported)
    Cone map status (cone modes only)
```

The exact UI layout should match the application's existing toolkit and visual style.

## 3. Required algorithms and source code

These are the eight requested methods. The relative quality and cost descriptions are qualitative, not hardware benchmarks. Actual performance must be measured in this application.

| Algorithm | Visual quality (typical) | Relative GPU cost | Extra preprocessing | Primary implementation |
|---|---|---|---|---|
| Basic Parallax Mapping | Low | Low | None | O3DE |
| Steep Parallax Mapping | Moderate | Low–moderate | None | O3DE |
| Parallax Occlusion Mapping (POM) | High | Moderate | None | O3DE |
| Contact Refinement Parallax Mapping (CRPM) | High–very high | Moderate | None | O3DE |
| Relief Mapping | High–very high | Moderate–high | None | O3DE |
| Relaxed Cone Step Mapping (RCSM) | High–very high | Material-dependent, potentially efficient | Cone map | Get Relief! |
| Robust Cone Step Mapping (2024) | High–very high | Material-dependent, potentially efficient | Compatible robust cone map | Bundas102 research implementation |
| Silhouette Parallax Mapping (SPOM) | High–very high, including outlines | Implementation-dependent | Shell/bounding geometry setup where required; no cone map for Apate | Apate |

### Primary sources — four repositories covering the eight methods

**O3DE — first five algorithms**

- Repository: https://github.com/o3de/o3de
- Actual parallax shader: https://github.com/o3de/o3de/blob/development/Gems/Atom/Feature/Common/Assets/ShaderLib/Atom/Features/ParallaxMapping.azsli
- Contains selectable basic, steep, POM, relief and contact refinement methods; examine quality settings, self-shadowing and depth offset support.
- Previously identified license: MIT or Apache-2.0. Verify the exact file notices and dependencies before reuse. Native source is AZSL/HLSL-like; extract the relevant mathematics and adapt bindings, sampling and coordinate conventions to the existing renderer.

**Get Relief! — Relaxed Cone Step Mapping**

- Repository: https://github.com/Ryan-DowlingSoka/ReliefMapping
- Shader directory (verify actual branch/path): https://github.com/Ryan-DowlingSoka/ReliefMapping/tree/main/Shaders
- NVIDIA original algorithm, with reference code: https://developer.nvidia.com/gpugems/gpugems3/part-iii-rendering/chapter-18-relaxed-cone-stepping-relief-mapping
- Previously identified license: MIT for Get Relief! Verify file notices. Extract the cone-map generator and shader tracing/refinement logic without importing Unreal Engine dependencies. NVIDIA reference code has its own terms; verify before copying.

**Robust Cone Step Mapping (2024)**

- Repository: https://github.com/Bundas102/robust-cone-map
- Research paper: https://diglib.eg.org/handle/10.2312/sr20241146
- Locate `Conemap.cs.slang`, `FindIntersection.slang`, `Parallax.ps.slang`, `Refinement.slang`, or their current equivalents in the repository. Verify exact paths and source contents. The reference uses Slang shaders and NVIDIA Falcor C++ infrastructure. Extract or independently implement only the required algorithm and preprocessing in the native renderer.
- **License is not confirmed. Publicly visible source is not necessarily open-source. Do not copy or port copyright-protected code without an applicable license or permission.** If permission is unavailable, investigate an independently written implementation from permitted published algorithm descriptions, check any applicable patent or other restrictions, and document provenance. If lawful implementation cannot be established, report this specific blocker rather than shipping unauthorized code or falsely labeling a substitute as robust cone mapping.

**Apate — Silhouette Parallax Mapping**

- Repository: https://github.com/owenyuwono/apate
- Shader reference (verify actual path): https://github.com/owenyuwono/apate/blob/main/src/shell.glsl
- Previously identified license: MIT for code; verify assets and dependencies separately. Extract the GLSL tracing and shell/bounding geometry approach without importing Three.js. True silhouette relief requires a rendering representation covering displaced pixels beyond the ordinary flat face. A UV shift or edge discard alone is not equivalent to the full silhouette algorithm. Support the existing preview meshes appropriately; report limitations on arbitrary geometry, curved surfaces, seams, and open edges rather than hiding them.

### Additional comparison/reference sources

- LearnOpenGL basic shader: https://github.com/JoeyDeVries/LearnOpenGL/tree/master/src/5.advanced_lighting/5.1.parallax_mapping
- LearnOpenGL steep shader: https://github.com/JoeyDeVries/LearnOpenGL/tree/master/src/5.advanced_lighting/5.2.steep_parallax_mapping
- LearnOpenGL POM shader: https://github.com/JoeyDeVries/LearnOpenGL/tree/master/src/5.advanced_lighting/5.3.parallax_occlusion_mapping
- LearnOpenGL explanation: https://learnopengl.com/Advanced-Lighting/Parallax-Mapping
- Multi-mode Godot-style shader with self-shadowing: https://gist.github.com/network-dev/3d235a45cb5bb1cefebf7521253c0ce0
- Original CRPM description: https://andreariccardi.artstation.com/blog/3VPo/a-new-approach-for-parallax-mapping-presenting-the-contact-refinement-parallax-mapping-technique
- Relief mapping C++/GLSL example: https://github.com/AlexandreGIRARD/relief_mapping
- Relief fragment shader: https://github.com/AlexandreGIRARD/relief_mapping/blob/master/fragment.glsl
- PlayCanvas adaptive POM: https://github.com/playcanvas/engine
- PlayCanvas documentation: https://github.com/playcanvas/developer-site/blob/main/docs/user-manual/graphics/physical-rendering/parallax-mapping.md

Use these as alternatives and comparison material; importing all repositories is unnecessary. LearnOpenGL tutorial licensing was previously reported as CC BY-NC 4.0; verify source-file-specific permissions independently, especially for commercial use. The Gist was previously reported as MIT; verify its notice and provenance. All links and license descriptions are research leads from our earlier discussion, not independently reverified for this brief. Record exact commit hashes, licenses, and any modifications for code actually reused. Update third-party notices accurately; do not invent copyright ownership or license permissions.

## 4. Implementation details for each mode

Basic: use view direction in tangent space to calculate a simple height-based UV offset. Steep: march through depth layers to find a crossing. POM: refine the layer crossing by interpolation. CRPM: use coarse marching followed by finer contact refinement within the crossing interval. Relief: implement the reference coarse intersection search and binary or equivalent refinement. RCSM: trace with its compatible relaxed cone map, then refine the crossing. Robust: use the distinct robust cone construction and tracing/refinement rules from the 2024 method; do not just rename RCSM. Silhouette: use a suitable expanded shell or bounding geometry and per-pixel surface intersection, clipping where appropriate, so actual visible outlines can change.

Use shared utility functions for tangent-space view/light directions, height-map sampling, texture derivatives, UV wrapping, height conventions, depth scaling and safeguards. Keep the methods individually identifiable and testable. Sample base color, roughness, metallic, normal and other relevant material maps consistently at the final displaced UV. Handle mirrored UVs, invalid tangent frames, near-zero view-angle denominators, grazing angles, texture seams, repeat tiling, precision, filtering and mip levels. Use explicit gradients or LOD where divergent tracing makes implicit derivatives unreliable. Guard against NaNs, out-of-bounds samples and runaway loops. Preserve the existing rendering pipeline's color-space conventions; treat height and cone textures as linear data.

Only implement depth buffer offsets and self-shadowing where mathematically correct and supported by the existing graphics pipeline. Test depth ordering and interactions with the original displacement technique. Parallax alone is not real displaced geometry; do not claim that ordinary POM modifies the physical mesh or exports geometry.

## 5. Cone map preprocessing, caching and export

A height map describes surface elevations. A cone map stores additional precomputed information used to skip empty space during ray traversal. This shifts some work from real-time rendering to material preparation; it does not eliminate GPU tracing every frame. Camera movement and lighting changes must not trigger regeneration.

- Implement cone-map generation for RCSM and Robust Cone Step Mapping using their respective mathematical requirements. Do not assume the two cone formats are interchangeable; verify their conventions and correctness.
- Prefer GPU compute shaders if supported by the existing backend. If not, consider GPU render passes or a practical CPU fallback. Do not introduce CUDA-only hardware requirements unless already appropriate to the project.
- Generate when a cone mode is selected and its required map is missing, or when a relevant input changes. Invalidate on height-map content/resolution, wrapping/boundary behavior, generator version, and any height/depth convention or scale parameter baked into the map. Avoid regenerating for unrelated material edits or camera movement. If strength changes can be handled analytically at render time, do not unnecessarily rebuild.
- Debounce interactive height-map edits and schedule generation without blocking the UI/render loop unnecessarily. Use the existing application's safe resource lifetime and synchronization mechanisms. Prevent stale jobs from replacing newer results. Display generation status. While generating, use a clearly identified temporary fallback such as POM, or disable the cone effect with an explicit status; never pretend fallback is the selected algorithm.
- Cache generated maps in memory and, where appropriate, on disk using a deterministic key derived from all relevant inputs. Reuse across materials that share identical compatible height data. Consider memory budget and disposal.
- Select a texture format with sufficient precision, preserve conservative/robust bounds under filtering and mipmapping, and verify tile boundaries. Record generation time, resolution, format and memory cost. Avoid unverified lossy compression of safety-critical cone bounds.
- Add optional export of cone maps alongside standard material maps. Include metadata describing generator/algorithm version, height convention, scale assumptions, resolution, wrapping, encoding and required shader interpretation. Preserve existing exports. If the application already has a texture export UI, integrate there rather than adding a duplicate subsystem.

## 6. Performance requirements

- Optimize real-time preview while rotating, orbiting, zooming, and moving through the scene. A precomputed cone map still incurs per-pixel shader work each frame. Do not promise a speedup without measurement.
- Implement quality controls and, if useful, optional adaptive sampling based on viewing angle, projected detail size and distance. Prefer a configurable fade to normal mapping at distance instead of hard visible transitions. Manual comparison mode must keep the selected algorithm active so benchmarks are meaningful.
- Keep expensive paths disabled when not selected. Avoid per-frame shader compilation, unnecessary texture uploads, repeated cone generation, and blocking GPU readbacks. Ensure shader loops have reasonable bounds and early termination.
- Consider large screen-filling architectural materials, shallow angles, thin/deep features, high-resolution height maps and multiple preview materials. Texture lookups, divergence, bandwidth, shadow rays and fill rate all affect performance.

## 7. Validation and acceptance criteria

First capture a baseline build and screenshots if the environment permits. Add or run relevant automated tests, then build using the project's real toolchain. Do not claim GUI or GPU verification if the environment lacks a working graphics device.

Verify the renamed Displacement control retains its behavior and old projects load without visual changes. Verify the new Parallax slider works independently, zero disables relief, Off preserves normal mapping, all eight modes are independently selectable and actually distinct, and saved settings survive reopening. Verify transitions between modes and compatible preview shapes. Confirm only the active algorithm runs. Verify cone map generation, invalidation, cache reuse, texture export, and absence of regeneration during camera movement. Test cancellation or superseding generation when height maps change repeatedly. Confirm normal maps, lighting and all material texture outputs remain functional. Verify silhouette changes the rendered outline where applicable, not merely interior UVs.

Use the same height map, geometry, camera, resolution, lighting and strength to compare methods on brick/mortar, stone, fine engraved details, sharp ridges and smooth gradients, at normal and grazing angles. Include tile seams and silhouette edges. Measure GPU frame time (prefer GPU timestamps), FPS, preprocessing duration and texture memory under comparable settings, with shadows both off and on where supported. Report actual GPU and test conditions; distinguish measured data from estimates. Check artifacts such as missed thin features, stair-stepping, swimming, flicker, incorrect depth and silhouette clipping. Record any limitations or methods not fully implemented.

## 8. Implementation workflow and final deliverables

Work in the existing project and respect its coding conventions. Inspect repository instructions and current changes before editing. Do not overwrite unrelated user work. Implement in manageable stages: baseline/audit; UI and common shader interface; first five algorithms; cone preprocessing and tracing; silhouette; persistence/export; tests and profiling. Continue through the stages rather than stopping after a proposal. If an algorithm is blocked by licensing or a genuine technical dependency, complete the other modes and document the exact blocker, without misrepresenting completion.

Deliver the working source changes, build/test results, an explanation of the graphics API and shader language discovered, a file-by-file summary, source provenance and required license notices, a table of algorithms actually implemented and tested, and a description of any remaining limitations. Include instructions for using the new controls and cone map export. Do not report successful tests that were not run. Do not change project licensing merely to incorporate a dependency without the owner's explicit approval.
