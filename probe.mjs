import { chromium } from "playwright-core";
export async function launch() {
  return chromium.launch({
    channel: "chrome",
    headless: true,
    args: [
      "--enable-unsafe-webgpu",
      "--enable-features=Vulkan",
      "--use-angle=vulkan",
      "--disable-vulkan-surface",
      "--ignore-gpu-blocklist",
    ],
    env: {
      ...process.env,
      VK_DRIVER_FILES: "/usr/share/vulkan/icd.d/nvidia_icd.json",
      __NV_PRIME_RENDER_OFFLOAD: "1",
    },
  });
}
