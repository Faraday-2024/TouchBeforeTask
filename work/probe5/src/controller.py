"""Small online interface. Loads fixed fitted tables, never gets a bank or a fault state."""
from pathlib import Path
import numpy as np

class Recheck:
    """One call to start per round, one call to choose, then one update.
    Integer memory codes 0..3 and readouts 0..7 follow the stored bin edges.
    The action names L/R refer to pad indices 0/1. No business probe is 'none'.
    """
    names=('none','slide_L','press_L','slide_R','press_R')
    def __init__(self,path=None):
        path=path or Path(__file__).resolve().parent.parent/'results'/'controller.npz'
        with np.load(path,allow_pickle=False) as f:
            self.tables={k:f[k] for k in f.files}
        self.h=float(self.tables['hazard'])
        self.grid=len(self.tables['net'])-1
        self.restart()

    def restart(self):
        self.good=.99
        self.stage='start'

    def code(self,friction_proxy,softness_proxy):
        return 2*int(friction_proxy>=self.tables['edges0'][1])+int(softness_proxy>=self.tables['edges1'][1])

    def sense_bin(self,kind,value):
        if kind not in ('slide','press') or not np.isfinite(value):
            raise ValueError('expected slide or press and a finite reading')
        return int(np.searchsorted(self.tables['edges2' if kind=='slide' else 'edges3'],value,side='right'))

    @staticmethod
    def validate(x,limit):
        if not isinstance(x,(int,np.integer)) or not 0<=x<limit:
            raise ValueError('invalid code')
        return int(x)

    def start(self,left,right):
        if self.stage!='start':
            raise RuntimeError('finish previous observation before starting')
        self.mem=self.validate(left,4),self.validate(right,4)
        self.cell=int(np.rint(self.grid*self.good))
        self.a=int(self.tables['act'][(self.cell,)+self.mem])
        self.stage='choose'
        return self.names[self.a]

    def choose(self,reading=None):
        if self.stage!='choose':
            raise RuntimeError('call start before choose')
        if self.a==0 and reading is not None:
            raise ValueError('no current probe was purchased')
        d=self.validate(reading,8) if self.a else 0
        side=int(self.tables['pick'][(self.cell,)+self.mem+(d,)])
        self.m=self.mem[side]
        same=self.a>0 and (self.a-1)//2==side
        self.free=same and self.a%2==1
        self.s=d if self.free else None
        self.c=4+8*self.m+d if same and not self.free else self.m
        pos=self.grid*self.good
        i=min(int(pos),self.grid-1)
        w=pos-i
        self.net=None if self.free else float((1-w)*self.tables['net'][i,self.c]+w*self.tables['net'][i+1,self.c])
        self.pay=not self.free and self.net>1.e-10
        self.stage='outcome'
        return side,self.pay

    def update(self,selected_cost,audit_bin=None):
        if self.stage!='outcome':
            raise RuntimeError('no pending decision')
        if not np.isfinite(selected_cost):
            raise ValueError('feedback must be finite')
        if self.pay:
            self.s=self.validate(audit_bin,8)
        elif audit_bin is not None:
            raise ValueError('unsolicited audit result')
        if self.s is not None:
            y=int(np.searchsorted(self.tables['target'][self.m],selected_cost,side='right'))
            z=self.good*float(self.tables['lr'][self.c,self.s,y])
            self.good=z/(1-self.good+z)
        self.good=self.h+(1-2*self.h)*self.good
        self.stage='start'
        return self.good

    def normalized_cost(self,slip_mm,peak_newtons):
        return float(.5*(slip_mm/self.tables['scale'][0]+peak_newtons/self.tables['scale'][1]))
