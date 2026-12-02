import torch
from torch.utils.data import DataLoader
from torchvision import datasets,transforms
import time 
import os
import statistics 
import torch.nn as nn
import torch.nn.functional as F



if __name__ == "__main__":
    #数据下载
    train_data=datasets.MNIST(
        root='data',
        train=True,
        download=True,
        transform=transforms.ToTensor(),
    )
    loader=DataLoader(train_data,batch_size=64,shuffle=True,num_workers=6)
    t=[]
    for i in range(1,6):
        t_total=0.00
        t0=time.perf_counter()
        for images,labels in loader:
            t1=time.perf_counter()
            t_total+=t1-t0
            t0=time.perf_counter()
        t.append(t_total)
    print(f"数据加载时间是{sum(t)/5:.4f}")

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1=nn.Linear(28*28,128)
            self.fc2=nn.Linear(128,10)

        def forward(self,x):
            x=x.view(-1,28*28)
            x=F.relu(self.fc1(x))
            x=self.fc2(x)
            return x

    s=nn.CrossEntropyLoss()
    def run_test(threads,seed):
        torch.manual_seed(seed)
        torch.set_num_threads(threads)
        train_data=datasets.MNIST(
            root='data',
            train=True,
            download=True,
            transform=transforms.ToTensor(),
        )
        test_data=datasets.MNIST(
                    root='data',
                    train=False,
                    download=True,
                    transform=transforms.ToTensor(),
                ) 
        test_loader=DataLoader(test_data,batch_size=64,shuffle=True)
        loader=DataLoader(train_data,batch_size=64,shuffle=True)
        model=Net()
        model.eval()
        optim=torch.optim.Adam(model.parameters(),lr=0.001)           
        t_total=0.0
        t0=time.perf_counter()
        for images,labels in loader:
            output=model(images)
            loss=s(output,labels)
            optim.zero_grad()
            loss.backward()
            optim.step()
            t1=time.perf_counter()
            t_total+=t1-t0
            t0=time.perf_counter()

        right=0
        model.train()
        with torch.no_grad():
            for images,labels in test_loader:
                pred=model(images).argmax(dim=1)
                right+=(pred==labels).sum().item()
        acc=right/len(test_data)*100
        return t_total,acc

    seeds=[42,43,44,45,46]
    print("逻辑核数:",os.cpu_count(),"当前默认线程数:",torch.get_num_threads())
    for threads in [1,2,4,os.cpu_count()]:
         times,accs=[],[]
         for seed in seeds:
             t,acc=run_test(threads,seed)
             times.append(t)
             accs.append(acc)
         print(f"threads={threads}时训练时间是{statistics.mean(times):.4f}秒"
               f"+-{statistics.stdev(times):.4f}秒",
               f"准确率{statistics.mean(accs):.2f}%+-{statistics.stdev(accs):.3f}%")
