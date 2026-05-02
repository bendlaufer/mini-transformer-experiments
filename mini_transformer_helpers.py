# Helper functions for the Transformer implementation (with help from Karpathy's minGPT)

import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
import random
import torch
import torch.nn as nn
from torch.nn import functional as F
import pickle
import scipy.stats as ss
import patsy
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn import tree
import sklearn.metrics as metrics
from scipy.stats import pearsonr

#DATA GENERATION

def legal_moves(d,loc):
    if d==loc:
        return [0]
    elif loc==0:
        return [1]
    return [0,1]

def generate_legal_string(q_0=3, d=100,length=32,method='reflect'):
    return_str = ""
    #spaces = np.array([0]*d)
    loc = q_0
    for l in range(length):
        legal_move_list = legal_moves(d,loc)
        if len(legal_move_list)>1:
            new_direction = random.randint(0, 1)
        else:
            if method=='absorb':
                return return_str
            new_direction=legal_move_list[0]
        return_str = return_str + str(new_direction)
        loc = loc + 2*int(new_direction)-1
        if loc<0 or loc>d:
            print("ERROR: OUT OF BOUNDS. There should be no out of bounds.")
            return return_str
        #spaces[loc]=1
        
    return return_str

def get_df_for_analysis(input_instructions_df,length,other_columns = []):
    
    output_instructions_df = pd.DataFrame(columns = ['instructions']+['f'+str(i) for i in list(range(length))]+['model','temperature'])
    output_instructions_df['instructions']=input_instructions_df['instructions']
    for c in other_columns:
        output_instructions_df[c]=input_instructions_df[c]

    output_instructions_df.iloc[:,1:length+1]=np.matrix.transpose(np.array([[inst[j] if (len(inst)>j) else None for inst in rw_training_df['instructions']] for j in range(length)]))

    output_instructions_df['ends_early']=output_instructions_df['f%s'%str(length-1)].isna()
    output_instructions_df['ends_late']=np.greater([len(i) for i in output_instructions_df['instructions']],length)#output_instructions_df['f%s'%str(length-1)].isna()

    output_instructions_df['legal']=True
    output_instructions_df['num_switches']=0
    output_instructions_df['boundary_freq']=0
    output_instructions_df['starting_run']=0
    output_instructions_df['avg_run']=0
    output_instructions_df['max_run']=0
    
    legal=[]
    num_switches=[]
    boundary_freq=[]
    starting_run=[]
    avg_run=[]
    max_run=[]
    
    for i in range(len(output_instructions_df)):
        if i % 5000 == 0:
            print(i)
        current_position = q_0
        runs = []
        run_len = 1
        legal_i = True
        num_switches_i = 0
        boundary_freq_i = 0
        for j in range(np.min([len(output_instructions_df.loc[i,'instructions']),length])):
            current_position = current_position + 2*int(output_instructions_df.loc[i,'f'+str(j)])-1
            if current_position<0 or current_position>d:
                legal_i=False
            if j>0 and output_instructions_df.loc[i,'f'+str(j)] != output_instructions_df.loc[i,'f'+str(j-1)]:
                num_switches_i += 1
                runs = runs + [run_len]
                run_len=1
            if j>0 and output_instructions_df.loc[i,'f'+str(j)] == output_instructions_df.loc[i,'f'+str(j-1)]:
                run_len+=1
                #output_instructions_df.loc[i,'num_switches'] += 1
            if current_position==0:
                boundary_freq_i += 1
        runs = runs + [run_len]
        runs = np.array(runs).astype(float)
        
        #Append lists
        legal = legal + [legal_i]
        num_switches = num_switches + [num_switches_i]
        boundary_freq = boundary_freq + [boundary_freq_i]
        starting_run = starting_run + [runs[0]*(2*int(output_instructions_df.loc[i,'f0'])-1)]
        avg_run = avg_run + [np.mean(runs)]
        max_run = max_run + [np.max(runs)]
        
    output_instructions_df['legal']=legal
    output_instructions_df['valid']=np.logical_and(np.logical_and(output_instructions_df['legal'],np.logical_not(output_instructions_df['ends_early'])),np.logical_not(output_instructions_df['ends_late']))
    output_instructions_df['num_switches']=num_switches
    output_instructions_df['boundary_freq']=boundary_freq
    output_instructions_df['starting_run']=starting_run
    output_instructions_df['avg_run']=avg_run
    output_instructions_df['max_run']=max_run
    
    del runs, legal,num_switches,boundary_freq,starting_run,avg_run,max_run
    
    return output_instructions_df


def get_means_df(dataframe, num_moves=32, num_positions=100,drop=True,q_0 = 3):
    means_df = pd.DataFrame(columns = ['moves','position','count','mean'])
    means_df['moves'] = [-1]*(num_moves-1)*num_positions
    if drop:
        pd_toy = dataframe[[len(dataframe['instructions'][i])>=num_moves for i in range(len(dataframe))]].copy().reset_index(drop=True)
        print("Number of observations dropped: ", len(dataframe)-len(pd_toy))
    else:
        pd_toy = dataframe.copy().reset_index(drop=True)
    means_df_index = 0
    for i in range(num_moves-1):
        pd_toy['list_totals'] = [sum([2*int(s)-1 for s in pd_toy.loc[idx,'instructions'][:i]]) for idx in range(len(pd_toy))]
        for j in [int(la)-np.ceil(num_positions/2) for la in range(num_positions)]:
            instructions_relevant = [2*int(instr[i:i+1])-1 for instr in pd_toy[pd_toy['list_totals']==j]['instructions']]
            count_ij = len(instructions_relevant)
            if count_ij>0:
                mean_ij = np.mean(instructions_relevant)
            else:
                mean_ij = 0
            means_df.loc[means_df_index,'moves']=i
            means_df.loc[means_df_index,'position']=j+q_0
            means_df.loc[means_df_index,'count']=count_ij
            means_df.loc[means_df_index,'mean']=mean_ij
            means_df_index = means_df_index + 1
            
    return means_df

def plot_means_df(input_df,length,description='ADD DESCRIPTION',save=False,suffix=''):
    fig, ax = plt.subplots(1,3,figsize=[8,5],width_ratios=[5, 1,1])
    means_df=input_df[input_df['count']>0].reset_index(drop=True)
    ax[0].quiver(list(means_df['moves']),list(means_df['position']),[.5]*len(means_df),list(means_df['mean']))
    ax[0].axhline(d+.1)
    ax[0].axhline(-0.1)
    ax[0].set_title("Mean navigations, %s" % description)
    ax[0].set_ylabel("Position")
    ax[0].set_xlabel("Token Position")

    means_df['mean_times_count']=np.multiply(means_df['mean'],means_df['count'])
    overall_means = np.divide(means_df.groupby(['position']).sum()['mean_times_count'],means_df.groupby(['position']).sum()['count'])
    ax[1].quiver([0]*len(overall_means),list(overall_means.index),[1]*len(overall_means),list(overall_means),width=.02,scale=5, scale_units="width"
                )
    ax[1].axhline(0-.1)
    ax[1].axhline(d+.1)
    ax[1].set_xticks([])
    ax[1].set_title("Overall")
    
    training_means_df['position']=training_means_df['position'].astype(int)
    df_for_plotting=training_means_df.loc[training_means_df['moves']==length-2].groupby('position').sum().astype(int)
    sns.heatmap(df_for_plotting.sort_values(by='position',ascending=False)[['count']])
    ax[2].set_ylabel("")
    #sns.heatmap(data=df_for_plotting[['f1']],xticklabels=[None],yticklabels=df_for_plotting['end_position'])#,ax=ax[2])
    #fmt = lambda x, pos: 'x={:f}\npos={:f}'.format(x, pos)
    #ax[2].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(fmt))
    #ax[2].set_yticklabels(np.round(ax[2].get_yticks()))

    ax[2].set_title("End position")
    #print(overall_means)
    
    if save:
        plt.savefig('mean_navigations_m%s.png' % i, bbox_inches='tight', dpi=300)


# GPT IMPLEMENTATION

# data loading
def get_batch(split):
    # generate a small batch of data of inputs x and targets y
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

class Head(nn.Module):
    """ one head of self-attention """

    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B,T,C = x.shape
        k = self.key(x)   # (B,T,C)
        q = self.query(x) # (B,T,C)
        # compute attention scores ("affinities")
        wei = q @ k.transpose(-2,-1) * C**-0.5 # (B, T, C) @ (B, C, T) -> (B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf')) # (B, T, T)
        wei = F.softmax(wei, dim=-1) # (B, T, T)
        wei = self.dropout(wei)
        # perform the weighted aggregation of the values
        v = self.value(x) # (B,T,C)
        out = wei @ v # (B, T, T) @ (B, T, C) -> (B, T, C)
        return out

class MultiHeadAttention(nn.Module):
    """ multiple heads of self-attention in parallel """

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out

class FeedFoward(nn.Module):
    """ a simple linear layer followed by a non-linearity """

    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    """ Transformer block: communication followed by computation """

    def __init__(self, n_embd, n_head):
        # n_embd: embedding dimension, n_head: the number of heads we'd like
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedFoward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

# super simple bigram model
class BigramLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()
        # each token directly reads off the logits for the next token from a lookup table
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd) # final layer norm
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        # idx and targets are both (B,T) tensor of integers
        tok_emb = self.token_embedding_table(idx) # (B,T,C)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device)) # (T,C)
        x = tok_emb + pos_emb # (B,T,C)
        x = self.blocks(x) # (B,T,C)
        x = self.ln_f(x) # (B,T,C)
        logits = self.lm_head(x) # (B,T,vocab_size)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens, temperature=1.0):
        # idx is (B, T) array of indices in the current context
        for _ in range(max_new_tokens):
            # crop idx to the last block_size tokens
            idx_cond = idx[:, -block_size:]
            # get the predictions
            logits, loss = self(idx_cond)
            # focus only on the last time step
            logits = logits[:, -1, :] / temperature # becomes (B, C)
            # apply softmax to get probabilities
            probs = F.softmax(logits, dim=-1) # (B, C)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1) # (B, 1)
            # append sampled index to the running sequence
            idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)
        return idx
    

