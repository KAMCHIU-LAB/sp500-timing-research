"""Evaluate a fixed seven-group SPY model on complete month-end snapshots."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd

GROUPS = {
    'trend': ['momentum12','drawdown252'], 'breadth':['sector_breadth'],
    'activity':['volume_ratio','signed_volume'], 'risk':['vol21','implied_minus_realized'],
    'fundamentals':['distribution_yield','profit_yoy'], 'economy':['unemployment_gap','cpi_yoy'],
    'rates':['curve_pp','credit_pp']}
SECTORS='XLB XLE XLF XLI XLK XLP XLU XLV XLY'.split()
FULL_START=pd.Timestamp('2006-11-30')
CUT=pd.Timestamp('2020-11-30')
TRAIN_START=pd.Timestamp('2000-01-01')

def read_dates(path,col='date'):
    frame=pd.read_csv(path,parse_dates=[col]).set_index(col).sort_index()
    if not frame.index.is_unique:raise ValueError(f'Duplicate date in {path}')
    return frame

def asof_rates(folder,dates,days):
    raw=read_dates(folder/'rates.csv')
    audit=pd.read_csv(folder/'vintage_audit.csv',parse_dates=['decision','cutoff','vintage_obs_date'])
    audit=audit[audit.trading_day_lookback_after_lag5.eq(0)].set_index(['decision','field'])
    audited_from={field:audit.xs(field,level='field').index.min() for field in ['credit_pp','curve_pp']}
    out=[]; details=[]
    for day in dates:
        i=days.get_loc(day)
        if i<5:continue
        cutoff=days[i-5]; row={}
        for name in ['curve_pp','credit_pp']:
            if day>=audited_from[name]:
                if (day,name) not in audit.index:raise ValueError(f'Missing rate vintage audit for {day}, {name}')
                rec=audit.loc[(day,name)]
                if rec.cutoff!=cutoff:raise ValueError('Rate cutoff does not match market calendar')
                seen,value=rec.vintage_obs_date,rec.vintage_value
                source='archived'
            else:
                matches=raw.loc[:cutoff,name].dropna()
                seen=matches.index[-1] if len(matches) else pd.NaT
                value=matches.iloc[-1] if len(matches) else np.nan
                source='historical_proxy'
            good=pd.notna(seen) and pd.Timedelta(0)<=cutoff-seen<=pd.Timedelta(days=10)
            row[name]=value if good else np.nan
            details.append((day,name,cutoff,seen,source,good))
        row['date']=day;out.append(row)
    return pd.DataFrame(out).set_index('date'),pd.DataFrame(details,columns=['decision','name','cutoff','source_day','source_type','fresh'])

def make_panel(folder,through):
    feed=read_dates(folder/'spy_ohlcv.csv')
    if through>feed.index[-1].to_period('M'):raise ValueError('Price inputs do not cover cutoff')
    feed=feed.loc[:through.end_time]
    if not (feed[['adj_close','close','volume']]>0).all().all():raise ValueError('Invalid prices or volume')
    price=feed.adj_close
    days=price.index
    ends=price.groupby(days.to_period('M')).tail(1)
    dates=ends.index
    x=pd.DataFrame(index=dates)
    x['momentum12']=100*np.log(ends/ends.shift(12))
    x['drawdown252']=100*(price/price.rolling(252).max()-1)
    sectors=read_dates(folder/'sector_adj_close.csv')[SECTORS].reindex(days)
    moving=sectors.rolling(200).mean()
    x['sector_breadth']=100*sectors.gt(moving).mean(axis=1).where(moving.notna().all(axis=1))
    vol=feed.volume
    x['volume_ratio']=np.log(vol.rolling(21).mean()/vol.rolling(126).mean())
    x['signed_volume']=(vol*np.sign(price.diff())).rolling(21).sum()/vol.rolling(21).sum()
    rv=100*np.sqrt(252)*np.log(price).diff().rolling(21).std(ddof=1)
    x['vol21']=rv
    vix=read_dates(folder/'vix.csv').vix_close.reindex(days).ffill(limit=1)
    x['implied_minus_realized']=vix-rv
    payouts=read_dates(folder/'cash_distributions.csv','ex_date').amount
    x['distribution_yield']=[100*payouts[(payouts.index>d-pd.DateOffset(years=1))&(payouts.index<=d)].sum()/feed.at[d,'close'] for d in dates]
    econ=read_dates(folder/'econ_monthly.csv')
    x[['profit_yoy','cpi_yoy']]=econ[['profit_yoy','cpi_yoy']]
    u=pd.read_csv(folder/'unrate_releases.csv',parse_dates=['asof','observation_date']).dropna(subset=['value'])
    if (u.observation_date>=u['asof']).any():raise ValueError('Premature unemployment observation')
    groups={t:g.sort_values('observation_date').tail(12).value for t,g in u.groupby('asof')}
    keys=pd.DatetimeIndex(sorted(groups))
    for d in dates:
        j=keys.searchsorted(d,side='right')-1
        if j>=0:
            h=groups[keys[j]]
            if len(h)==12:x.loc[d,'unemployment_gap']=h.iloc[-1]-h.mean()
    rates,audit=asof_rates(folder,dates,days)
    x[['curve_pp','credit_pp']]=rates[['curve_pp','credit_pp']]
    nxt=pd.Series(days,index=days).shift(-1)
    x['entry']=nxt.reindex(dates);x['exit']=x.entry.shift(-1)
    x['future_return']=100*np.log(x.exit.map(price)/x.entry.map(price))
    x=x.loc[TRAIN_START:].copy()
    # Structural gaps must not silently turn into synthetic neutral market data.
    core=[s for cols in GROUPS.values() for s in cols if s!='credit_pp']
    if x[core].isna().any().any():raise ValueError(f'Incomplete primary data: {x[core].isna().sum().to_dict()}')
    if not np.isfinite(x[core]).all().all():raise ValueError('Nonfinite primary feature')
    return x,price,audit

def estimate(panel,groups,fee,begin=TRAIN_START):
    names=[n for cols in groups.values() for n in cols]
    penalty=np.diag([len(cols) for cols in groups.values() for _ in cols])
    rows=[];state=1
    x=panel[names].to_numpy(dtype=float)
    y=panel.future_return.to_numpy()
    band=100*np.log((1+fee)/(1-fee))
    for i,day in enumerate(panel.index):
        eligible=((panel.index>=begin)&panel.exit.le(day)&panel.future_return.notna()).to_numpy()
        n=int(eligible.sum())
        rec={'decision':day,'n':n,'previous':state,'threshold':band}
        if n>=60:
            raw=x[eligible];target=y[eligible]
            mean=np.nanmean(raw,axis=0)
            scale=np.nanstd(raw,axis=0)
            scale=np.where(scale>1e-12,scale,1.)
            if not np.isfinite(mean).all():raise ValueError('Feature with no training history')
            def transform(a):
                return np.clip(np.nan_to_num((a-mean)/scale,nan=0.0),-3,3)
            z=transform(raw);q=transform(x[i]);zm=z.mean(axis=0)
            centered=z-zm
            beta=np.linalg.solve(centered.T@centered/n+penalty,centered.T@(target-target.mean())/n)
            intercept=target.mean()-zm@beta
            forecast=float(intercept+q@beta)
            if forecast>band:state=1
            elif forecast<-band:state=0
            rec.update(intercept=intercept,forecast=forecast,sample_mean=target.mean(),last_known_target=panel.exit[eligible].max())
            for name,b,v in zip(names,beta,q):
                rec['z_'+name]=v;rec['beta_'+name]=b;rec['contrib_'+name]=b*v
        rec['target']=state
        rows.append(rec)
    return pd.DataFrame(rows).set_index('decision')

def daily_replay(price, panel, signals, fee, first):
    decisions=pd.Series(signals.target.to_numpy(),index=panel.entry)
    decisions=decisions[decisions.index.notna()]
    w=decisions.reindex(price.index).ffill().fillna(1).loc[first:].astype(int)
    p=price.loc[w.index]; change=w.diff();change.iloc[0]=w.iloc[0]
    gross=1+w.shift().fillna(0)*p.pct_change().fillna(0)
    friction=np.where(change>0,1/(1+fee),np.where(change<0,1-fee,1.))
    return pd.DataFrame({'spy_price':p,'stock_after_close':w,'nav':(gross*friction).cumprod(),'hold':p/p.iloc[0]/(1+fee)},index=p.index)

def score(daily, first, last, inception):
    sub=daily.loc[first:last]; years=(last.to_period('M')-first.to_period('M')).n/12
    if years<=0:raise ValueError('Evaluation window too short')
    row={}
    for col in ['nav','hold']:
        series=sub[col];initial=1 if first==inception else series.iloc[0]
        row[col+'_cagr']=(series.iloc[-1]/initial)**(1/years)-1
        row[col+'_mdd']=(series/series.cummax().clip(lower=initial)-1).min()
    change=sub.stock_after_close.diff().dropna()
    row.update(buys=int((change>0).sum()),sells=int((change<0).sum()),switches=int(change.abs().sum()),
        annual_oneway_turnover=change.abs().sum()/years,exposure=sub.stock_after_close.iloc[:-1].mean(),
        excess_pp=100*(row['nav_cagr']-row['hold_cagr']))
    return row

def trades(daily,signals,panel,fee):
    w=daily.stock_after_close
    event=signals.copy();event['fill']=panel.entry
    event=event[event.target!=event.previous].dropna(subset=['fill']).set_index('fill')
    event=event.loc[event.index>=w.index[0]]
    event=event[['previous','target','forecast','threshold']]
    event['spy_adjusted_close']=daily.spy_price.reindex(event.index)
    sold=w.index[0] if not w.iloc[0] else None
    rows=[]
    for d,s in w[w.diff().abs().eq(1)].items():
        if s==0:sold=d
        elif sold is not None:
            ratio=daily.spy_price[d]/daily.spy_price[sold]
            left=(sold==w.index[0] and w.iloc[0]==0)
            rows.append([sold,d,not left,left,ratio-1,(1 if left else (1-fee)/(1+fee))/ratio])
            sold=None
    if sold is not None:
        d=w.index[-1];ratio=daily.spy_price[d]/daily.spy_price[sold]
        left=(sold==w.index[0] and w.iloc[0]==0)
        rows.append([sold,d,False,left,ratio-1,((1+fee) if left else (1-fee))/ratio])
    return event,pd.DataFrame(rows,columns=['sold','rebought_or_end','completed','already_cash_at_start','spy_return','relative_factor'])

def run(folder,out,through):
    panel,price,audit=make_panel(folder,through)
    end=price.index[-1]
    out.mkdir(parents=True,exist_ok=True)
    datasets={'full':GROUPS,'two_feature_control':{'trend':['momentum12'],'economy':['unemployment_gap']}}
    datasets.update({'without_'+g:{k:v for k,v in GROUPS.items() if k!=g} for g in GROUPS})
    rows=[];quality=[]
    for label,groups in datasets.items():
        for fee in ([.0005,.002] if label=='full' else [.0005]):
            s=estimate(panel,groups,fee)
            d=daily_replay(price,panel,s,fee,FULL_START)
            windows={'all':(FULL_START,end)}
            if end>CUT:windows.update(first14=(FULL_START,CUT),last6=(CUT,end))
            for per,(a,b) in windows.items():
                rows.append(dict(rule=label,cost=fee,period=per,**score(d,a,b,FULL_START)))
            test=s.join(panel[['future_return']]).loc[FULL_START:].dropna(subset=['forecast','future_return'])
            residual=test.future_return-test.forecast
            quality.append(dict(rule=label,cost=fee,months=len(test),r2=1-(residual**2).sum()/((test.future_return-test.sample_mean)**2).sum(),
                direction=np.sign(test.forecast).eq(np.sign(test.future_return)).mean(),always_up=(test.future_return>0).mean()))
            if label=='full' and fee==.0005:
                s.to_csv(out/'signals.csv');d.to_csv(out/'daily.csv',index_label='date')
                event,episodes=trades(d,s,panel,fee)
                event.to_csv(out/'trades.csv');episodes.to_csv(out/'episodes.csv',index=False)
    panel.to_csv(out/'features.csv',index_label='decision')
    audit.to_csv(out/'rates_audit.csv',index=False)
    m=pd.DataFrame(rows);m.to_csv(out/'metrics.csv',index=False)
    pd.DataFrame(quality).to_csv(out/'forecast_quality.csv',index=False)
    print(m[(m.rule=='full')|(m.rule=='two_feature_control')].round(5).to_string(index=False))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through',required=True,help='Last completed month, YYYY-MM')
    parser.add_argument('--data',type=Path,default=Path(__file__).resolve().parent/'inputs')
    parser.add_argument('--out',type=Path,default=Path('results'))
    args=parser.parse_args()
    run(args.data,args.out,pd.Period(args.through,freq='M'))
