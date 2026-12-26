# Custom 3D Models (Optional)

Drop any `.glb`, `.gltf`, or `.obj` files into this folder (`public/models/`) and register their filenames in `manifest.json` to override the instant procedural point-cloud generators using `THREE.MeshSurfaceSampler`.

Example `manifest.json`:

```json
{
  "lily": null,
  "dragon": "dragon.glb",
  "butterfly": "morpho.obj",
  "tree": null
}
```

Any slot left as `null` immediately uses the built-in procedural generator from `lib/morphShapes.ts`.
