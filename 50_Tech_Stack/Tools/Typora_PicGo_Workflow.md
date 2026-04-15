Typora 配合 PicGo 和阿里云 OSS 是极其经典且高效的“纯文本+云图床”解决方案。这套组合能让你的 Markdown 拥有丝滑的本地书写体验，同时彻底解决 GitHub 仓库被图片撑爆的隐患。

整个配置过程分为三步：云端准备、中转配置、本地打通。

### 第一步：阿里云 OSS 端配置（准备“云仓库”）

1. **开通与创建 Bucket（存储空间）：**
    
    - 登录阿里云控制台，开通“对象存储 OSS”服务。
        
    - 新建一个 Bucket，命名（例如 `ysu-ai-knowledge`）。
        
    - **关键设置**：读写权限必须设置为 **“公共读” (Public Read)**，否则 Typora 和 GitHub 无法直接渲染加载图片。
        
2. **获取访问凭证 (AccessKey)：**
    
    - 在阿里云控制台右上角头像处，点击“AccessKey 管理”。
        
    - （强烈推荐）创建一个 RAM 子用户，仅授予 `AliyunOSSFullAccess` 权限，以保证主账号安全。
        
    - 生成并保存好 **`AccessKey ID`** 和 **`AccessKey Secret`**。这就像是你图床的账号和密码，关掉页面后 Secret 就看不到了，务必先复制下来。
        
3. **确认存储区域 (Region)：**
    
    - 在你的 Bucket 概览页，找到并记录下“地域节点”（例如华北2是 `oss-cn-beijing`）。
        

---

### 第二步：PicGo 端配置（配置“搬运工”）

PicGo 是连接本地与云端的桥梁。建议直接下载带图形界面的 [PicGo App](https://github.com/Molunerfinn/PicGo/releases)。

1. 打开 PicGo 主界面，在左侧菜单选择 **图床设置 -> 阿里云 OSS**。
    
2. 填写刚才获取的信息：
    
    - **设定 KeyId**：填入你的 `AccessKey ID`。
        
    - **设定 KeySecret**：填入你的 `AccessKey Secret`。
        
    - **设定存储空间名**：你的 Bucket 名称（如 `ysu-ai-knowledge`）。
        
    - **确认存储区域**：例如 `oss-cn-beijing`。
        
    - **指定存储路径**：建议填入 `img/` 或 `assets/`。这样上传的图片会自动放在 Bucket 的这个文件夹下，方便日后管理。
        
3. 点击 **确定**，并点击 **设为默认图床**。
    
4. **进阶设置（推荐）**：在 PicGo 的“PicGo 设置”中，开启 **“时间戳重命名”**。这样你随意截图粘贴时，PicGo 会自动用时间戳重命名图片，彻底杜绝同名图片覆盖的 Bug。
    

---

### 第三步：Typora 端打通（实现无感上传）

最后一步，让 Typora 在你执行粘贴操作时，自动唤醒 PicGo。

1. 打开 Typora，进入 **偏好设置 (Preferences) -> 图像 (Image)**。
    
2. 在“插入图片时...”的下拉菜单中，选择 **“上传图片”**。
    
3. 勾选 **“对本地位置的图片应用上述规则”** 和 **“对网络位置的图片应用上述规则”**。
    
4. 在“上传服务设定”中：
    
    - 上传服务选择 **`PicGo.app`**。
        
    - PicGo 路径：点击右侧的文件夹图标，找到你电脑上 PicGo 应用程序的安装路径（Windows 通常在 `C:\Users\你的用户名\AppData\Local\Programs\PicGo\PicGo.exe`，Mac 则是 `/Applications/PicGo.app`）。
        
5. 点击下方的 **“验证图片上传选项”**。Typora 会尝试通过 PicGo 上传两张测试图片。如果弹出绿色的“验证成功”字样，并显示了 `https://...` 开头的图片链接，说明全链路打通。