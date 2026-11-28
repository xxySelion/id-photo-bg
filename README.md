# 证件照换底 · 纯前端 GitHub Pages 版

100% 纯静态网页，无需服务器、无需 Python 后端，可直接部署到 **GitHub Pages / Cloudflare Pages / Vercel** 并分享链接给他人使用。所有抠图与压缩均在访问者的浏览器本地完成，照片绝不上传到任何服务器。

## 功能特性
- **任意背景抠图**：内置 `MODNet` 人像抠图模型（24.7 MB）与 `ONNX Runtime Web`，同源托管、无外部 CDN 依赖、首次加载后自动缓存到浏览器。
- **无白边 / 无杂色边**：纯前端实现前景颜色去污与确定前景原像素锁定，保持肤色与衣物原色不变。
- **一键切换底色**：标准蓝（`#418DD9`）、标准红（`#98000F`）、纯白（`#FFFFFF`）、浅蓝/亮红/浅灰及自定义色盘，支持快捷键 `1 / 2 / 3` 与按住对比原图；支持一寸/小一寸/大一寸/二寸/小二寸（300 DPI）标准尺寸裁剪与拖拽缩放微调。
- **按体积导出 + 选择保存位置**：支持无损 PNG、高清 JPG，以及 `≤ 30KB / 100KB / 200KB / 300KB / 500KB / 1MB` 快捷导出；点击时先弹出保存位置窗口（Chrome/Edge）或确认弹窗，不静默下载。

## 部署到 GitHub Pages 步骤
1. 在 GitHub 上打开仓库 [xxySelion/id-photo-bg](https://github.com/xxySelion/id-photo-bg)。
2. 推送本目录全部文件至 `main` 分支（包含 `index.html`、`matting.js`、`.nojekyll`、`models/modnet.onnx`、`vendor/ort/*`；所有单文件均小于 25 MB，无需 Git LFS）：
   ```bash
   git push -u origin main
   ```
3. 打开仓库 **Settings** → **Pages** → **Build and deployment** → Source 选择 **Deploy from a branch** → Branch 选择 `main` / `/ (root)` → 点击 **Save**。
4. 等待约 1 分钟即可获得公开访问链接：https://xxyselion.github.io/id-photo-bg/

## 本地预览测试
由于浏览器安全策略不允许 `file://` 直接加载 ES Module 与 WASM，本地预览需启动任意静态服务器，例如：
```bash
python -m http.server 8766 --directory web-pages
```
然后访问 http://127.0.0.1:8766 即可。
