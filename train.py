import torch
from torch.utils.data import DataLoader
from torchvision import datasets,transforms

train_data=datasets.MNIST(
    root="data",   #下载到哪里
    train=True,    ##下载训练集,False是下载测试集
    download=True, ##如果本地没有就自动下载
    transform=transforms.ToTensor(),
)

#batch_size表示每批次处理多少张图,shuffle表示每批次就打乱一次顺序
loader=DataLoader(train_data, batch_size=64, shuffle=True)

#每运行一次next拿到的数据都不相同!!!!!images表示的是图片本身,labels是图片上的数字(正确答案)
images, labels=next(iter(loader))
print("图片的批次形状: ",images.shape)
print("标签批次形状:",labels.shape)
print("前10个标签:",labels[:10])

import torch.nn as nn
import torch.nn.functional as F

"""
nn.Linear(a,b):a代表输入的特征量,b代表处理这些数据的神经元数量
x.view(-1,n):n在某种程度上可以说只要能被总元素数整除,比如此例中总元素数是64*28*28
"""
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1=nn.Linear(28*28, 128) #输入28*28个数据,交给128个神经元处理
        self.fc2=nn.Linear(128,10)  #接住上层输出的128个数据,交给10个神经元处理
            
    def forward(self,x):
        x=x.view(-1,28*28)
        x=F.relu(self.fc1(x))
        x=self.fc2(x)
        return x

model=Net()
print(model)
total=sum(m.numel() for m in model.parameters() )
print(f"总参数量:{total:,}")

images,labels=next(iter(loader))
m=model(images)
print("输出形状:",m.shape)

import torch.optim as optim
import time
model=Net()
##nn.CrossEntropyLoss()是检查正确值与模型猜测值之间的差距,可以理解为老师给一个题目打分
##optim.Adam(model.parameters(),lr=0.001)表示每一批次后对所有可学习参数调整,0.001基础步长系数
m=nn.CrossEntropyLoss()
s=optim.Adam(model.parameters(),lr=0.001)

for i in range(1):
    t0=time.perf_counter()
    for batch_idx,(images,labels) in enumerate(loader):
        output=model(images)   #output表示的是模型给0-9每个数据打的分,分越高说明模型越认为那个数字是正确答案
        loss=m(output,labels)  ##将labels这个正确答案与模型给的这个正确答案的分数对比,通过softmax转化成概率p,loss=-log(p)
        s.zero_grad()          #必须手动清零,否则会每次默认累加
        loss.backward()
        s.step()
        if batch_idx %200==0:
           print(f"第{batch_idx}批,loss={loss.item():.4f}")
    t1=time.perf_counter()
    print(f"完成一轮需要{t1-t0:.5f}秒的时间")