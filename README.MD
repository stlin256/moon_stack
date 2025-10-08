# 用于月亮堆栈的脚本

通常，我们会使用Photoshop进行月亮图像的对齐和堆栈

但是，当磁盘空间不足的时候，很容易出现暂存盘已满的情况

![alt text](images/image.png)

有时，Photoshop的对齐也不尽如人意，甚至会莫名其妙卡死
![alt text](images/image-1.png)
为此，我使用Gemini创建了以下两个脚本：
```bash
align_crop.py
stack.py
```
将这两个python脚本放置到你那堆月亮图像的文件夹内：

&emsp;&emsp;先运行``align_crop.py``，它会以第一张月亮照片为位置基准，使用**旋转**、**平移**操作进行对齐。
![alt text](images/image-2.png)

&emsp;&emsp;然后运行**stack.py**，它会对图像进行锐度分析，然后按照锐度次序堆叠，并输出前``10%, 25%, 50%, 75%, 90%, 95%, 100%``图像的堆栈结果，并输出清晰度排名。
![alt text](images/image-3.png)
![alt text](images/image-4.png)

&emsp;&emsp;最后，你只需要将最合适的图像加以锐化，就能得到美丽的月亮图像。
![alt text](images/moon251006.png)
![alt text](images/moon_stack_max.png)

---
本脚本使用多线程设计，效率快，同时占用临时空间小

本脚本或许可以用于其他画面堆栈