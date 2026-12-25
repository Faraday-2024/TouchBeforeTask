from experiment7e import *
from scoring7e import summarize
def shifts():
    simulate([x+'_'+k for x in ['brief','fade'] for k in 'sp'],seed=783219,prefix='time_')
    summarize('time_')
if __name__=='__main__':execute('time',shifts)
