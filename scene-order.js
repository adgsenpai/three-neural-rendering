export function sceneOrder(first, count, reverse) {
  const ids = Array.from({ length: count }, (_, i) => first + i);
  return reverse ? ids.reverse() : ids;
}
