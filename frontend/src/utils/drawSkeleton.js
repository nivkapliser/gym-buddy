// Renders the pose skeleton overlay. Landmarks are MediaPipe normalized
// landmarks ({x, y, z} in [0,1], unmirrored); x is flipped at draw time
// because the video preview is CSS-mirrored.
const CONNECTIONS = [
  [11, 12], // shoulders
  [11, 13], [13, 15], // left arm
  [12, 14], [14, 16], // right arm
  [11, 23], [12, 24], [23, 24], // torso
  [23, 25], [25, 27], // left leg
  [24, 26], [26, 28]  // right leg
];

const JOINTS = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28];

export default function drawSkeleton(landmarks, ctx, width, height) {
  ctx.clearRect(0, 0, width, height);
  if (!landmarks || landmarks.length === 0) return;

  const px = (p) => (1 - p.x) * width;
  const py = (p) => p.y * height;

  // Connect joints with glowing cyan tubes
  ctx.strokeStyle = '#00f0ff';
  ctx.lineWidth = 4;
  ctx.shadowColor = '#00f0ff';
  ctx.shadowBlur = 8;
  ctx.lineCap = 'round';

  CONNECTIONS.forEach(([i1, i2]) => {
    const p1 = landmarks[i1];
    const p2 = landmarks[i2];
    if (p1 && p2) {
      ctx.beginPath();
      ctx.moveTo(px(p1), py(p1));
      ctx.lineTo(px(p2), py(p2));
      ctx.stroke();
    }
  });

  // Draw glowing neon lime nodes at key anatomical locations
  ctx.fillStyle = '#c3f53c';
  ctx.shadowColor = '#c3f53c';
  ctx.shadowBlur = 12;

  JOINTS.forEach((idx) => {
    const p = landmarks[idx];
    if (p) {
      ctx.beginPath();
      ctx.arc(px(p), py(p), 6, 0, 2 * Math.PI);
      ctx.fill();

      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 2;
      ctx.shadowBlur = 0;
      ctx.beginPath();
      ctx.arc(px(p), py(p), 6, 0, 2 * Math.PI);
      ctx.stroke();
      ctx.shadowBlur = 12;
      ctx.shadowColor = '#c3f53c';
    }
  });
  ctx.shadowBlur = 0;
}
