"""Clean the USDA GA4 export (USDA _Dataset_Raw.xlsx) into one tidy long table and flag likely bot traffic.

Usage: python clean_usda.py [path/to/USDA _Dataset_Raw.xlsx] [output_dir]
One output row = page x date x country x device. See bot_filtering_note.md for the rules.
"""
import sys, os
import numpy as np
import pandas as pd, openpyxl
SRC='/mnt/project-files/USDA _Dataset_Raw.xlsx'
def load():
    wb=openpyxl.load_workbook(SRC,read_only=True)
    out=[]
    for ws in wb.worksheets:
        rows=list(ws.iter_rows(values_only=True))
        dev=rows[6]; met=rows[7]
        data=[r for r in rows[9:] if r and any(v is not None for v in r)]
        dims=['page_title','month','day','country','page_path']
        cols=dims+[f'{d}|{m}' for d,m in zip(dev[5:],met[5:])]
        df=pd.DataFrame([list(r[:len(cols)]) for r in data],columns=cols)
        df.insert(0,'page',ws.title)
        out.append(df)
    return out

MET={'Active users':'active_users','Total users':'total_users','Returning users':'returning_users','Sessions':'sessions',
'Engaged sessions':'engaged_sessions','Views per session':'views_per_session','Average session duration':'avg_session_duration_s',
'Bounce rate':'bounce_rate','Event count':'event_count','Exits':'exits'}
def build():
    parts=[];checks=[]
    for df in load():
        dims=['page','page_title','month','day','country','page_path']
        devcols=[c for c in df.columns if '|' in c]
        devices=sorted({c.split('|')[0] for c in devcols})
        for d in devices:
            sub=df[dims+[c for c in devcols if c.startswith(d+'|')]].copy()
            sub.columns=dims+[MET[c.split('|')[1]] for c in sub.columns[len(dims):]]
            sub['device']=d
            parts.append(sub)
    long=pd.concat(parts,ignore_index=True)
    return long


PAGE_KEY={'Homepage':'homepage','Radio Page':'radio','Press Release Page':'press_releases','Product of USA Page':'product_of_usa',
          'Grants and Loans Page':'grants_and_loans','Veterans':'veterans','Disaster Resources Page':'disaster_resources'}
MIN_ROW_SESS=42      # ~3 raw observations (GA values come in steps of ~13.9)
MIN_ROW_USERS=280    # ~20 raw users before "zero returning users" means anything
MIN_SEG_SESS=280

def clean():
    L=build()
    L=L[L.device!='Totals']
    num=['active_users','total_users','returning_users','sessions','engaged_sessions','views_per_session',
         'avg_session_duration_s','bounce_rate','event_count','exits']
    L=L[(L[['active_users','total_users','sessions','event_count','exits']]!=0).any(axis=1)].copy()
    L['page']=L.page.map(PAGE_KEY)
    L['month']=L.month.astype(int); L['day']=L.day.astype(int)
    # GA range 2025-09-08..2026-09-08 with no year column
    L['year']=np.where((L.month>9)|((L.month==9)&(L.day>=8)),2025,2026)
    L['date']=pd.to_datetime(dict(year=L.year,month=L.month,day=L.day))
    L['date_ambiguous']=(L.month==9)&(L.day==8)   # Sep 8 2025 and Sep 8 2026 are merged by GA
    L['page_title_garbled']=L.page_title.str.contains('�')
    L['access_denied_title']=L.page_title.str.contains('Access denied',case=False)
    for c in ['active_users','total_users','returning_users','sessions','engaged_sessions','event_count','exits']:
        L[c]=L[c].round().astype(int)
    L['new_users_est']=(L.total_users-L.returning_users).clip(lower=0)
    s=L.sessions.replace(0,np.nan)
    L['engagement_rate']=L.engaged_sessions/s
    L['events_per_session']=L.event_count/s
    L['views_est']=(L.views_per_session*L.sessions).round().astype(int)
    L['returning_share']=L.returning_users/L.active_users.replace(0,np.nan)
    L['low_volume']=L.sessions<MIN_ROW_SESS

    # ---------- segment level: page x country x device over the full year
    L['_dxs']=L.avg_session_duration_s*L.sessions
    seg=L.groupby(['page','country','device']).agg(seg_sess=('sessions','sum'),seg_eng=('engaged_sessions','sum'),
        seg_ret=('returning_users','sum'),seg_act=('active_users','sum'),seg_dxs=('_dxs','sum'),seg_ev=('event_count','sum'),
        seg_median_sess=('sessions','median'))
    seg['seg_eng_rate']=seg.seg_eng/seg.seg_sess
    seg['seg_ret_share']=seg.seg_ret/seg.seg_act
    seg['seg_avg_dur']=seg.seg_dxs/seg.seg_sess
    seg['seg_ev_per_sess']=seg.seg_ev/seg.seg_sess
    big=seg.seg_sess>=MIN_SEG_SESS
    seg['S1_no_returning']=big&(seg.seg_ret_share<0.02)
    seg['S2_low_engagement']=big&(seg.seg_eng_rate<0.15)
    seg['S3_short_sessions']=big&(seg.seg_avg_dur<10)
    seg['S4_few_events']=big&(seg.seg_ev_per_sess<1.5)
    seg['S5_zero_returning_large']=(seg.seg_sess>=5000)&(seg.seg_ret_share<0.005)
    sc=['S1_no_returning','S2_low_engagement','S3_short_sessions','S4_few_events']
    seg['seg_score']=seg[sc].sum(axis=1)
    seg['segment_bot']=(seg.seg_score>=2)|seg.S5_zero_returning_large
    L=L.join(seg[['seg_median_sess','seg_score','segment_bot']+sc+['S5_zero_returning_large']],on=['page','country','device'])

    # ---------- row level (day x country x device), only judged with enough volume
    ok=~L.low_volume
    L['R1_spike']=ok&(L.sessions>=500)&(L.sessions>10*L.seg_median_sess)
    L['R2_short_sessions']=ok&(L.avg_session_duration_s<5)
    L['R3_low_engagement']=ok&(L.engagement_rate<0.10)
    L['R4_no_returning']=(L.active_users>=MIN_ROW_USERS)&(L.returning_share<0.02)
    L['R5_few_events']=ok&(L.events_per_session<1.5)
    L['R6_access_denied']=L.access_denied_title
    rc=['R1_spike','R2_short_sessions','R3_low_engagement','R4_no_returning','R5_few_events','R6_access_denied']
    L['row_score']=L[rc].sum(axis=1)
    L['row_bot']=(L.row_score>=2)|L.R6_access_denied
    # a spike on its own is usually a real news event (e.g. Oct 2025 shutdown), so it does not make a row 'suspect'
    quality=L[['R2_short_sessions','R3_low_engagement','R4_no_returning','R5_few_events']].sum(axis=1)
    L['bot_flag']=np.select([L.segment_bot|L.row_bot, quality==1],['likely_bot','suspect'],'human')
    L['bot_reasons']=L.apply(lambda r:';'.join([c for c in ['segment_bot']+rc if r[c]]),axis=1)
    L=L.drop(columns=['_dxs'])
    order=['page','page_title','page_title_garbled','page_path','date','year','month','day','date_ambiguous','country','device',
           'active_users','total_users','new_users_est','returning_users','sessions','engaged_sessions','engagement_rate',
           'views_per_session','views_est','avg_session_duration_s','bounce_rate','event_count','events_per_session','exits',
           'returning_share','low_volume','bot_flag','bot_reasons','row_score','seg_score','segment_bot']+rc+sc+['S5_zero_returning_large']
    L=L[order].sort_values(['page','date','country','device']).reset_index(drop=True)
    return L, seg


if __name__=='__main__':
    if len(sys.argv)>1: SRC=sys.argv[1]
    out=sys.argv[2] if len(sys.argv)>2 else '.'
    os.makedirs(out,exist_ok=True)
    L,seg=clean()
    L.to_csv(os.path.join(out,'usda_traffic_clean.csv'),index=False)
    seg.reset_index().drop(columns=['seg_dxs']).to_csv(os.path.join(out,'segment_bot_scores.csv'),index=False)
    daily=L.pivot_table(index=['page','date'],columns='bot_flag',values='sessions',aggfunc='sum',fill_value=0).reset_index()
    daily.columns.name=None
    daily.to_csv(os.path.join(out,'daily_sessions_by_page_and_flag.csv'),index=False)
    print(L.groupby('bot_flag').sessions.sum())
