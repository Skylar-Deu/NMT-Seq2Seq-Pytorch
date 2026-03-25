import re
# 用于构建网络结构和函数的torch工具包
import torch
import torch.nn as nn
import torch.nn.functional as F
from sympy.stats import sample_iter
from torch.utils.data import Dataset, DataLoader
# torch中预定义的优化方法工具包
import torch.optim as optim
import time
# 用于随机生成数据
import random
import matplotlib.pyplot as plt

device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SOS_token=0
EOS_token=1
MAX_LENGTH=10
data_path='./data/eng-fra-v2.txt'

def normalizeString(s):
    s=s.lower().strip()
    s=re.sub(r'([.!?])', r' \1', s)
    s=re.sub(r'[^a-zA-Z.!?]+', r' ', s)
    return s

def my_getdata():
    # 按行读取文本
    my_lines=open(data_path, encoding='utf-8').read().strip().split('\n')
    print(len(my_lines))
    # 按行清洗文本，构建英法对
    my_pairs=[[normalizeString(s) for s in l.split('\t')]for l in my_lines]
    print(len(my_pairs))
    print(my_pairs[:4])
    #构建英法词典
    english_word2index={'SOS':0, 'EOS':1}
    english_word_n=2

    french_word2index={'SOS':0,'EOS':1}
    french_word_n=2

    for pair in my_pairs:
        for word in pair[0].split(' '):
            if word not in english_word2index:
                english_word2index[word]=english_word_n
                english_word_n+=1

        for word in pair[1].split(' '):
            if word not in french_word2index:
                french_word2index[word]=french_word_n
                french_word_n+=1

    english_index2word={v:k for k, v in english_word2index.items()}
    french_index2word={v:k for k, v in french_word2index.items()}
    print(len(english_word2index))
    print(len(french_word2index))
    print(english_index2word)
    print(english_word_n)
    print(french_word_n)

    return english_word2index,english_index2word,english_word_n,french_word2index,french_index2word,french_word_n,my_pairs

(english_word2index,english_index2word,english_word_n,french_word2index,
 french_index2word,french_word_n,my_pairs)=my_getdata()

# 构建数据源
class MyPairsDataset(Dataset):
    def __init__(self,my_pairs):
        self.my_pairs=my_pairs
        self.sample_len=len(my_pairs)

    def __len__(self):
        return self.sample_len

    def __getitem__(self, index):
        index=min(max(index,0),self.sample_len-1)

        x=self.my_pairs[index][0]
        y=self.my_pairs[index][1]

        x = [english_word2index[word] for word in x.split(' ')]
        x.append(EOS_token)
        tensor_x=torch.tensor(x,dtype=torch.long,device=device)

        y = [french_word2index[word] for word in y.split(' ')]
        y.append(EOS_token)
        tensor_y = torch.tensor(y, dtype=torch.long, device=device)

        return tensor_x,tensor_y

# 构建数据迭代器
def dm_test_MyPairDataset():
    mypairdataset=MyPairsDataset(my_pairs)

    mydataloader=DataLoader(dataset=mypairdataset,batch_size=1,shuffle=True)

# 构建编码器
class EncoderRNN(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(EncoderRNN,self).__init__()
        self.input_size=input_size
        self.hidden_size=hidden_size
        # todo:编码器有两层
        self.embedding=nn.Embedding(input_size,hidden_size)
        self.gru=nn.GRU(hidden_size,hidden_size,batch_first=True)

    def forward(self,input,hidden):
        output=self.embedding(input)
        output, hidden=self.gru(output,hidden)
        return output,hidden

    def inithidden(self):
        return torch.zeros(1,1,self.hidden_size,device=device)

# 构建解码器
class DecoderRNN(nn.Module):
    def __init__(self,output_size,hidden_size):
        super(DecoderRNN,self).__init__()
        self.output_size=output_size
        self.hidden_size=hidden_size
        # todo:解码器有四层
        self.embedding=nn.Embedding(output_size,hidden_size)
        self.gru=nn.GRU(hidden_size,hidden_size)
        self.out=nn.Linear(hidden_size,output_size)
        self.softmax=nn.LogSoftmax(dim=-1)

    def forward(self,input,hidden):
        output=self.embedding(input)
        # 多线性层
        output=F.relu(output)
        output,hidden=self.gru(output,hidden)
        # 多out层
        output=self.softmax(self.out(output[0]))
        return output,hidden

    def inithidden(self):
        return torch.zeros(1,1,self.hidden_size,device=device)

# 注意力解码器
class AttnDecoderRNN(nn.Module):
    def __init__(self,output_size,hidden_size,dropout_p=0.1,max_length=MAX_LENGTH):
        super(AttnDecoderRNN,self).__init__()
        self.output_size=output_size
        self.hidden_size=hidden_size
        self.dropout_p=dropout_p
        self.max_length=max_length

        self.embedding=nn.Embedding(4345,256)
        self.attn=nn.Linear(self.hidden_size*2,self.max_length)
        self.attn_combine=nn.Linear(self.hidden_size*2,self.hidden_size)
        self.dropout=nn.Dropout(self.dropout_p)
        self.gru=nn.GRU(self.hidden_size,self.hidden_size,batch_first=True)
        self.out=nn.Linear(self.hidden_size,self.output_size)
        self.softmax=nn.LogSoftmax(dim=-1)

    def forward(self,input,hidden,encoder_outputs):
        embedded=self.embedding(input)
        embedded=self.dropout(embedded)
        attn_weights=F.softmax(self.attn(torch.cat((embedded[0],hidden[0]),1)),dim=1)
        attn_applied=torch.bmm(attn_weights.unsqueeze(0),encoder_outputs.unsqueeze(0))

        output=torch.cat((embedded[0],attn_applied[0]),1)
        output=self.attn_combine(output).unsqueeze(0)

        output=F.relu(output)

        output,hidden=self.gru(output,hidden)
        output=self.softmax(self.out(output[0]))

        return output,hidden,attn_weights

    def inithidden(self):
        return torch.zeros(1,1,self.hidden_size,device=device)

def dm_test_AttnDecoderRNN():
    mypairdataset=MyPairsDataset(my_pairs)

    mydataloader=DataLoader(dataset=mypairdataset,batch_size=1,shuffle=True)

    my_encoderrnn=EncoderRNN(english_word_n,256)

    my_attndecoderrnn=AttnDecoderRNN(french_word_n,256)

    for i,(x,y) in enumerate(mydataloader):
        hidden=my_encoderrnn.inithidden()
        print(x.shape,x)
        print(y.shape,y)

        output,hidden=my_encoderrnn(x,hidden)

        encode_output_c=torch.zeros(MAX_LENGTH,my_encoderrnn.hidden_size,device=device)
        for idx in range(output.shape[1]):
            encode_output_c[idx]=output[0,idx]

        for i in range(y.shape[1]):
            tmp=y[0][i].view(1,-1)
            output,hidden,attn_weights=my_attndecoderrnn(tmp,hidden,encode_output_c)
            print(output.shape)
            print(hidden.shape)
            print(attn_weights.shape)

        break


# todo:构建模型训练函数
mylr=1e-4
epochs=2
teacher_forcing_ratio=0.5
print_interval_num=1000
plot_interval_num=100

def Train_Iters(x,y,my_encoderrnn,my_attndecoderrnn,myadam_encode,myadam_decode,mycrossentropyloss):
    encode_hidden=my_encoderrnn.inithidden()
    encode_output,encode_hidden=my_encoderrnn(x,encode_hidden)
    # 解码参数1
    encode_output_c=torch.zeros(MAX_LENGTH,my_encoderrnn.hidden_size,device=device)
    for idx in range(x.shape[1]):
        encode_output_c[idx]=encode_output[0,idx]
    #解码参数2
    decode_hidden=encode_hidden
    # 解码参数3
    input_y=torch.tensor([[SOS_token]],device=device)

    myloss=0.0
    y_len=y.shape[1]

    use_teacher_forcing= True if random.random()<teacher_forcing_ratio else False
    if use_teacher_forcing:
        for idx in range(y_len):
            output_y,decode_hidden,attn_weight=my_attndecoderrnn(input_y,decode_hidden,encode_output_c)
            target_y=y[0][idx].view(1)
            myloss=myloss+mycrossentropyloss(output_y,target_y)
            # 强制输入正确的
            input_y=y[0][idx].view(1,-1)
    else:
        for idx in range(y_len):
            output_y,decode_hidden,attn_weight=my_attndecoderrnn(input_y,decode_hidden,encode_output_c)
            target_y=y[0][idx].view(1)
            myloss=myloss+mycrossentropyloss(output_y,target_y)
            # 不一样
            topv,topi=output_y.topk(1)
            if topi.squeeze().item()==EOS_token:
                break
            input_y=topi.detach()

    # 梯度清零
    myadam_encode.zero_grad()
    myadam_decode.zero_grad()

    # 反向传播
    myloss.backward()

    # 梯度更新
    myadam_encode.step()
    myadam_decode.step()

    return myloss.item()/y_len


def Train_seq2seq():
    mypairdataset=MyPairsDataset(my_pairs)
    mydataloader=DataLoader(dataset=mypairdataset,batch_size=1,shuffle=True)

    my_encoderrnn=EncoderRNN(2803,256)
    my_attndecoderrnn=AttnDecoderRNN(4345,256,0.1,10)

    # 优化器
    myadam_encoder=optim.Adam(my_encoderrnn.parameters(),lr=mylr)
    myadam_decoder=optim.Adam(my_attndecoderrnn.parameters(),lr=mylr)

    mycrossentropyloss=nn.NLLLoss()

    plot_loss_list=[]

    for epoch_idx in range(1,epochs+1):
        print_loss_total,plot_loss_total=0.0,0.0
        starttime=time.time()
        for item,(x,y) in enumerate(mydataloader,start=1):
            myloss=Train_Iters(x,y,my_encoderrnn,my_attndecoderrnn,myadam_encoder,myadam_decoder,mycrossentropyloss)
            print_loss_total+=myloss
            plot_loss_total+=myloss

            if item%print_interval_num==0:
                print_loss_avg=print_loss_total/print_interval_num
                print_loss_total=0
                print('轮次%d  损失%.6f 时间:%d' % (epoch_idx, print_loss_avg, time.time() - starttime))
            if item%plot_interval_num==0:
                plot_loss_avg=plot_loss_total/plot_interval_num
                plot_loss_list.append(plot_loss_avg)
                plot_loss_total=0

        torch.save(my_encoderrnn.state_dict(), './my_encoderrnn_%d.pth' % epoch_idx)
        torch.save(my_attndecoderrnn.state_dict(), './my_attndecoderrnn_%d.pth' % epoch_idx)

    plt.figure()
    plt.plot(plot_loss_list)
    plt.savefig('./s2sq_loss.png')
    plt.show()

    return plot_loss_list



if __name__=='__main__':
    Train_seq2seq()


