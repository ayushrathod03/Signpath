/* Our own examples: written descriptions, plus a hand drawing made from the model's
   landmarks. The dataset photos and videos are not published. */
export const LETTER_HOW = {
  A: "Make a fist with the thumb resting against the side of the index finger.",
  B: "Hold four fingers straight up and together, with the thumb folded across the palm.",
  C: "Curve the fingers and thumb into the shape of a C.",
  D: "Point the index finger up. The other fingers curve to touch the thumb.",
  E: "Bend all fingertips down to the thumb, which is folded across the palm.",
  F: "Touch the index fingertip to the thumb. The other three fingers are up and spread.",
  G: "Point the index finger sideways, with the thumb parallel to it.",
  H: "Point the index and middle fingers sideways, held together.",
  I: "Make a fist with only the little finger up.",
  J: "Start from I and draw a J in the air with the little finger.",
  K: "Index and middle fingers up in a V, with the thumb touching the middle finger.",
  L: "Index finger up and thumb out, making an L.",
  M: "Fold three fingers over the thumb.",
  N: "Fold two fingers over the thumb.",
  O: "Bring all fingertips to the thumb to make an O.",
  P: "The K shape, tipped so the middle finger points down.",
  Q: "The G shape, tipped so the index finger and thumb point down.",
  R: "Cross the middle finger over the index finger, both up.",
  S: "Make a fist with the thumb across the front of the fingers.",
  T: "Make a fist with the thumb tucked between the index and middle fingers.",
  U: "Index and middle fingers straight up, held together.",
  V: "Index and middle fingers up and spread apart.",
  W: "Index, middle and ring fingers up and spread apart.",
  X: "Make a fist with the index finger up and bent into a hook.",
  Y: "Thumb and little finger out, other fingers folded.",
  Z: "Draw a Z in the air with the index finger.",
};
export const WORD_HOW = {
  HELLO: "Flat hand, fingertips near your forehead. Move the hand outward, like a small salute.",
  THANKYOU: "Flat hand, fingertips at your chin. Move the hand forward and down toward the other person.",
  PLEASE: "Flat hand on the middle of your chest. Move it in a circle.",
  SORRY: "Fist on your chest. Move it in a circle.",
  YES: "Make a fist and nod it up and down at the wrist, like a nodding head.",
  NO: "Snap the index and middle fingers together onto the thumb.",
  HELP: "Rest a fist with the thumb up on your other flat palm, then lift both hands together.",
  GOOD: "Flat hand, fingertips at your chin. Bring it down so the back of the hand lands in your other palm.",
  WATER: "Hold up three fingers (the W shape) and tap the index finger on your chin twice.",
  EAT: "Bring the fingertips and thumb together and tap them at your mouth.",
  DRINK: "Curve the hand as if holding a cup and tip it toward your mouth.",
  MORE: "Bring the fingertips and thumb together on both hands, then tap the two hands together twice.",
  NAME: "Hold out two fingers together on each hand. Tap one pair on top of the other twice, making an X.",
  FRIEND: "Hook one index finger over the other, then swap so the other one is on top.",
  LOVE: "Cross both arms over your chest, hands closed, like a hug.",
  HAPPY: "Brush a flat hand upward on your chest twice, in small circles.",
  MOTHER: "Open hand, fingers spread. Tap the thumb on your chin.",
  FATHER: "Open hand, fingers spread. Tap the thumb on your forehead.",
  BOOK: "Put your palms together, then open them like a book.",
  SCHOOL: "Clap one flat hand down onto the other palm twice.",
};
const BONES = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12], [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17]];
const COLORS = ["#d97706", "#5b4bdb", "#0f766e", "#be185d", "#2563eb"];

/* Drawn mirrored, like the camera picture next to it. */
export function handSVG(f) {
  const p = Array.from({ length: 21 }, (_, i) => [-f[i * 3], f[i * 3 + 1]]);
  const xs = p.map((q) => q[0]), ys = p.map((q) => q[1]), pad = 0.12;
  const x0 = Math.min(...xs) - pad, y0 = Math.min(...ys) - pad;
  const n = (v) => v.toFixed(3), finger = (i) => COLORS[Math.floor((i - 1) / 4)];
  return `<svg viewBox="${n(x0)} ${n(y0)} ${n(Math.max(...xs) + pad - x0)} ${n(Math.max(...ys) + pad - y0)}" role="img" aria-label="Drawing of the handshape">
    <polygon points="${[0, 1, 5, 9, 13, 17].map((i) => p[i].map(n).join(",")).join(" ")}" fill="#d8d2fb"/>
    ${BONES.map(([a, b]) => `<line x1="${n(p[a][0])}" y1="${n(p[a][1])}" x2="${n(p[b][0])}" y2="${n(p[b][1])}" stroke="${b - a === 1 && a ? finger(b) : "#8f86cf"}" stroke-width=".05" stroke-linecap="round"/>`).join("")}
    ${p.map((q, i) => `<circle cx="${n(q[0])}" cy="${n(q[1])}" r=".035" fill="${i ? finger(i) : "#1f1b3a"}"/>`).join("")}</svg>`;
}
