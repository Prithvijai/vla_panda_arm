from lerobot.datasets import LeRobotDataset
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np

dataset = LeRobotDataset("KelinLiIC/maniskill-pickcube")

i = 0

fig, ax = plt.subplots()
ax.axis("off")
ims = []

while dataset[i]["episode_index"] < 1:
    
    combined_img = np.hstack([dataset[i]["observation.images.base_camera"].permute(1, 2, 0).numpy(), dataset[i]["observation.images.wrist_camera"].permute(1, 2, 0).numpy()])
    im = ax.imshow(combined_img, animated=True)

    txt = ax.text(0.05, 0.05, f"Action: {dataset[i]['action']}", transform=ax.transAxes, ha="left", va="center", color="white", fontsize=6)
    ims.append([im, txt])

    i+= 1

ani = animation.ArtistAnimation(fig, ims, interval=50, blit=True)
plt.show()
print(f"Episode 0 has {i} frames")
ani.save("episode0.gif", writer="pillow", fps=20)