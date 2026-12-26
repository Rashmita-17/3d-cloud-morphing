# 3D Cloud Morphing ✨

An interactive, real-time **3D Point-Cloud Morphing & Hand-Tracked Visualizer** built with **Next.js**, **Three.js**, and **MediaPipe Hands**. Hold, scale, shatter, and morph detailed 3D models (`Tulip`, `Dragon`, `Butterfly`, and `Bonsai Tree`) right over your live webcam feed using two-hand gestures.

---

## ✨ Features

- **Real-Time Two-Hand Tracking (`@mediapipe/tasks-vision`)**
  - **Right Hand (Anchor & Scale):** Positions a minimalist white 3D wireframe bounding cube around the active model; pinch thumb & index finger to scale smoothly.
  - **Left Hand (Scatter & Morph Trigger):** Open palm shatters the model into swirling glowing particles; closing into a fist pulls the particles back and reforms the next 3D model in the sequence.
- **Hybrid 3D Mesh + Particle Scatter**
  - Displays crisp, textured `.glb` 3D models when **FORMED**, then seamlessly cross-fades into a dynamic curl-noise particle vortex when **SCATTERING**.
- **Built-in Model Sequence**
  - `Tulip.glb` → `stylized_dragon.glb` → `morpho.glb` → `pine_bonsai_tree.glb` → *(loops)*
- **Auto-Cycle Sequence Mode**
  - Toggle automatic timed morphing even without using hand gestures.
- **Clean Record Mode**
  - One-key (`R`) toggle to hide all HUD elements and controls for crisp screen recordings and Instagram Reels.
- **Customizable Controls Drawer**
  - Adjust point density, repulsion/glow strength, background dimmer, model orientation, and auto-cycle interval.

---

## 🛠️ Tech Stack

- **Framework:** [Next.js](https://nextjs.org/) (App Router, TypeScript)
- **Styling:** [Tailwind CSS](https://tailwindcss.com/)
- **3D Rendering:** [Three.js](https://threejs.org/) (`GLTFLoader`, `MeshSurfaceSampler`, custom GLSL shaders)
- **Computer Vision:** [@mediapipe/tasks-vision](https://developers.google.com/mediapipe/solutions/vision/hand_landmarker) (`HandLandmarker`)

