import torch
from torch.utils.data import DataLoader
from torchvision import datasets,transforms
import time 
import torch.nn as nn
import torch.nn.functional as F

train_data=datasets.MNIST(
    root="data",   #下载到哪里
    train=True,    ##下载训练集,False是下载测试集
    download=True, ##如果本地没有就自动下载
    transform=transforms.ToTensor(),
)

#batch_size表示每批次处理多少张图,shuffle表示每批次就打乱一次顺序
loader=DataLoader(train_data, batch_size=64, shuffle=True,num_workers=0)

#每运行一次next拿到的数据都不相同!!!!!images表示的是图片本身,labels是图片上的数字(正确答案)
images, labels=next(iter(loader))
print("图片的批次形状: ",images.shape) ##[每批大小,通道,高,宽]
print("标签批次形状:",labels.shape)   ##256张图对应的正确答案
print("前10个标签:",labels[:10])         

import torch.nn as nn
import torch.nn.functional as F

"""
nn.Linear(a,b):a代表输入的特征量,b代表处理这些数据的神经元数量
x.view(-1,n):n在某种程度上可以说只要能被总元素数整除,比如此例中每批次总元素数是64*28*28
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


####测试模型准确率
test_data=datasets.MNIST(
    root='data',
    train=False,
    download=True,
    transform=transforms.ToTensor()
)

loader2=DataLoader(test_data,batch_size=64,shuffle=True)

right=0;
suml=0;
with torch.no_grad():
    for images,labels in loader2:
        output=model(images)
        loss=output.argmax(dim=1)
        right+=(loss==labels).sum().item()
        suml+=len(labels)

print(f"测试集准确率:{right/suml:.2%}")

##测试影响性能的因素
m=nn.CrossEntropyLoss()
t0=time.perf_counter()
t_data=[]
t_pre=[]
for i in range(1,5):
    t_wait=0.00
    t_total=0.00
    for images,labels in loader:
        t1=time.perf_counter()
        t_wait+=t1-t0
        output=model(images)
        loss=m(output,labels)
        s.zero_grad()
        loss.backward()
        s.step()
        t2=time.perf_counter()
        t_total+=t2-t1
        t0=time.perf_counter()
    print(f"完成一轮,加载数据的时间是{t_wait:.4f}秒,计算预测的时间是{t_total:.4f}秒")
    t_data.append(t_wait)
    t_pre.append(t_total)
print(f"完成一轮,加载数据的平均时间是{sum(t_data)/4:.4f},模型预测的平均时间是{sum(t_pre)/4:.4f}")

#测量batch_size对加载数据时间的影响
loader_test=DataLoader(train_data,batch_size=148,shuffle=True)
t=[]
for i in range(1,5):
    t_wait=0.0
    t0=time.perf_counter()
    for images,lables in loader_test:
         t1=time.perf_counter()
         t_wait+=t1-t0
         t0=time.perf_counter()
    print(f"每轮加载数据的总时间是{t_wait:.4f}")
    t.append(t_wait)
print(f"加载数据的平均时间是{sum(t)/4:.4f}")
#测量batch_size对准确率的影响
def test(m,seed):
    torch.manual_seed(seed)
    model=Net()
    opt2=optim.Adam(model.parameters(),lr=0.001)
    loader=DataLoader(train_data,batch_size=m,shuffle=True)
    ss=nn.CrossEntropyLoss()

    #模型训练
    for images,labels in loader:
        output=model(images)
        loss=ss(output,labels)
        opt2.zero_grad()
        loss.backward()
        opt2.step()

    #模型评估
    right=0.0
    with torch.no_grad():
        for images,labels in loader2:
            output=model(images)
            pred=output.argmax(dim=1)
            right+=(pred==labels).sum().item()
        return right/10000
seeds=[42,43,44,45,46]
import numpy as np
for i in [16,32,64,256,512,148]:
    res=[test(i,y) for y in seeds]
    print(f"batch_size为{i}时模型的准确率是{np.mean(res):.2%}+_{np.std(res):.2%}")
