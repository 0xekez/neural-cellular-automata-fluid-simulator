import matplotlib.pyplot as plt
import torch

import numpy as np

mean = np.array([0.485, 0.456, 0.406])
std = np.array([0.229, 0.224, 0.225])

color = torch.tensor([237, 142, 145]) / 255

class Viz:
    def __init__(self):
        self.lossHistory = []
        plt.ion()
        _, (ax1, ax2) = plt.subplots(2, 1, figsize=(6, 8))
        self.ax1 = ax1
        self.ax1.set_yscale('symlog')
        self.sc = self.ax1.scatter([],[],color='blue', alpha=0.5)
        self.ax2 = ax2
        self.tickCount = 0

    def tick(self, loss, x):
        self.tickCount += 1
        self.lossHistory.append(loss)
        if self.tickCount % 5 == 0:
            self.scatter()
            self.image(x)
            plt.pause(0.1)

    def scatter(self):
        x = range(len(self.lossHistory))
        self.sc.set_offsets(list(zip(x, self.lossHistory)))
        self.ax1.set_xlim(min(x)-1, max(x)+1)
        self.ax1.set_ylim(min(self.lossHistory)-1, max(self.lossHistory)+1)

    def image(self,x):
        x = torch.cat(torch.unbind(x, dim=0), dim=2)
        x = x[1,:,:] * color.reshape(3,1,1)
        x = x.cpu().numpy().transpose(1,2,0) * std + mean
        self.ax2.imshow(x)
        self.ax2.axis('off')

def levid(filename, imgs, upscale=1):
    import cv2
    height, width, channels = imgs[0].shape
    upscaleW, upscaleH = width*upscale, height*upscale
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(filename, fourcc, 15, (upscaleW, upscaleH))
    for img in imgs:
        upscaled_img = cv2.resize(img[...,::-1], (upscaleW, upscaleH), interpolation=cv2.INTER_NEAREST)
        out.write(upscaled_img)
    out.release()

def viz_model(modelfile, start=0, stop=200):
    from batch import CA
    with torch.no_grad():
        ca = CA(16,128)
        state_dict = torch.load(modelfile, torch.device('cpu'))
        ca.load_state_dict(state_dict)
        x = ca.seed(1,400)
        imgs = []
        for i in range(stop):
            x = ca(x)
            if i < start:
                continue
            img = torch.cat(torch.unbind(x, dim=0), dim=2)
            img = img[1,:,:] * color.reshape(3,1,1)
            img = img.cpu().numpy().transpose(1,2,0) * std + mean
            img = (img*255).clip(0,255).astype(np.uint8)
            imgs.append(img)
        levid(modelfile + ".mp4", imgs)

def load_ca(modelfile, ch=16, d=128):
    from batch import CA
    ca = CA(ch, d)
    state_dict = torch.load(modelfile, torch.device('cpu'))
    ca.load_state_dict(state_dict)
    return ca

def otoi(x):
    img = torch.cat(torch.unbind(x, dim=0), dim=2)
    img = img[:3,:,:] # * color.reshape(3,1,1)
    img = img.cpu().numpy().transpose(1,2,0) * std + mean
    img = (img*255).clip(0,255).astype(np.uint8)
    return img

def vis_twostep(model1, model2, steps=150):
    from batch import CA
    with torch.no_grad():
        ca1 = load_ca(model1)
        ca2 = load_ca(model2)
        x = ca1.seed(1, 400)
        imgs = []
        for i in range(steps):
            x = ca1(x)
            imgs.append(otoi(x))
        for i in range(steps):
            x = ca2(x)
            imgs.append(otoi(x))
        levid("twostepvis_"+model1+model2+".mp4",imgs)
