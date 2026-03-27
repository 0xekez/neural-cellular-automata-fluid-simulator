import torch
import torchvision

class LeConv(torchvision.models.inception.BasicConv2d):
    def forward(self, x):
        x = self.conv(x)
        self.last_conv = x
        x = self.bn(x)
        return torch.nn.functional.relu(x, inplace=True)

torchvision.models.inception.BasicConv2d = LeConv

ident = torch.tensor([[0.0,0.0,0.0],[0.0,1.0,0.0],[0.0,0.0,0.0]])
sobelX = torch.tensor([[-3.0,0.0,3.0],[-10.0,0.0,10.0],[-3.0,0.0,3.0]])
sobelY = sobelX.T
laplacian = torch.tensor([[1.0,2.0,1.0],[2.0,-12,2.0],[1.0,2.0,1.0]])

def circular_pad(x, p):
  x = torch.cat((x[...,-p:,:],x,x[...,:p,:]),dim=-2)
  x = torch.cat((x[...,-p:],x,x[...,:p]), dim=-1)
  return x
def perchannel_conv(x, filters):
  b, ch, h, w = x.shape
  x = x.reshape(b*ch, 1, h, w)
  # Pad circular
  x = circular_pad(x,1)
  x = torch.nn.functional.conv2d(x, filters[:,None])
  return x.reshape(b, -1, h, w)
def perception(x):
  filters = torch.stack([ident, sobelX, sobelY, laplacian])
  return perchannel_conv(x, filters)

class CA(torch.nn.Module):
  def __init__(self, channels=18, hiddenWidth=128):
    super().__init__()
    self.channels = channels
    self.l1 = torch.nn.Conv2d(channels*4, hiddenWidth, 1)
    self.l2 = torch.nn.Conv2d(hiddenWidth, channels, 1)
    self.l2.weight.data.zero_()
  def forward(self, x):
    xp = perception(x)
    xp = self.l2(self.l1(xp).relu())
    b,c,w,h = xp.shape
    update_mask = torch.rand(b,1,w,h)>0.5
    return x + xp*update_mask
  def seed(self, n, sz=128):
    return torch.zeros(n,self.channels,sz,sz)

from torchvision.models import inception_v3

def loss_fn(ch):
    net = inception_v3(weights='DEFAULT')
    net.eval()
    def loss(x):
        net(x)
        activation = net.Mixed_6d.branch_pool.last_conv[:,ch,:,:].mean()
        return -activation
    return loss

if __name__ == "__main__":
    import random
    import numpy as np
    from viz import Viz

    loss = loss_fn(128)
    bs = 4
    ch = 16
    ca = CA(ch,128)

    # ca.load_state_dict(torch.load("model_6c_40.pth"))
    # ca.l2.weight.data.zero_()

    opt = torch.optim.Adam(ca.parameters(), 1e-3)
    lr_sched = torch.optim.lr_scheduler.MultiStepLR(opt, [1000, 2000], 0.3)
    viz = Viz()
    with torch.no_grad():
        pool = ca.seed(256)
    for trainingStep in range(2000):
        with torch.no_grad():
            batch_idx = np.random.choice(len(pool), bs, replace=False)
            x = pool[batch_idx]
            if trainingStep%8==0:
                x[:1] = ca.seed(1)
        steps = random.randint(32, 64)
        for _ in range(steps):
            x = ca(x)
        xp = x[:,:3,:,:]
        # using abs instead of square on 6c_40 the model gets to -infinity error.
        clipLoss = xp.clip(0,1).sub(xp).square().sum() * 1e-5
        activation_loss = loss(xp)
        error = activation_loss + clipLoss
        with torch.no_grad():
            viz.tick(error,x)
            error.backward()
            for p in ca.parameters():
                p.grad /= (p.grad.norm()+1e-8)
            opt.step()
            opt.zero_grad()
            lr_sched.step()
            pool[batch_idx] = x
            if trainingStep % 10 == 0:
                torch.save(ca.state_dict(), "model_6d_128.pth")
        print(trainingStep, activation_loss.item())
