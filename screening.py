"""Materials Project ceramic screening. No API key is stored in this file."""
import os, math, json, getpass, zipfile
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Defined search scope, not every ceramic family. B can be a framework element in nitrides/carbides.
FRAMEWORK = set('Al Si Mg Ca Ti Zr Hf V Nb Ta Cr Mo W Sc Y B'.split())
ANIONS = ('O','N','C','B')
FAMILIES = {'O':'Oxide','N':'Nitride','C':'Carbide','B':'Boride'}
REFERENCES = ['MgO','SiC','Si3N4','Al2O3']
LIMITS = (0.05, 4.0, 150.0)
FIELDS = ['material_id','formula_pretty','elements','energy_above_hull','density','bulk_modulus','theoretical','volume','nsites']
TITLE='경량 구조 부품을 위한 열역학적 안정성과\n체적탄성률 기반 세라믹 소재 스크리닝'


def family(elements):
    s=set(map(str,elements))
    if not 2<=len(s)<=3: return None
    for a in ANIONS:
        if a in s:
            others=s-{a}
            if others and others <= FRAMEWORK: return FAMILIES[a]
            return None
    return None


def get_number(value):
    try:
        v=float(value)
        return v if math.isfinite(v) else np.nan
    except (ValueError,TypeError): return np.nan


def read_vrh(b):
    """Support current VRH objects and older course examples."""
    for name in ('vrh', 'k_vrh', 'VRH'):
        v=b.get(name) if isinstance(b,dict) else getattr(b,name,None)
        n=get_number(v)
        if math.isfinite(n): return n
    return np.nan


def fetch():
    from mp_api.client import MPRester
    from importlib.metadata import version
    key=os.getenv('MP_API_KEY') or getpass.getpass('Materials Project API key (hidden): ')
    if not key.strip(): raise ValueError('API key required')
    with MPRester(key) as mpr:
        docs=mpr.materials.summary.search(has_props=['elasticity'],num_elements=(2,3),fields=FIELDS)
        rows=[]
        for d in docs:
            k=read_vrh(getattr(d,'bulk_modulus',None))
            el=[str(e) for e in d.elements]
            rows.append(dict(material_id=str(d.material_id),formula=d.formula_pretty,elements=' '.join(el),family=family(el),ehull=get_number(d.energy_above_hull),density=get_number(d.density),K=k,theoretical=d.theoretical,volume=get_number(d.volume),nsites=get_number(d.nsites)))
        raw=pd.DataFrame(rows).drop_duplicates('material_id').reset_index(drop=True)
        raw['K_source']=np.where(raw.K.notna(),'summary','missing')
        scope=raw.family.notna()
        print(f'API rows: {len(raw):,}; ceramic scope: {scope.sum():,}; summary K in scope: {raw.loc[scope,"K"].notna().sum():,}')
        missing=raw.loc[scope & raw.K.isna(),'material_id'].tolist()
        if missing:
            print(f'Fetching missing K for {len(missing):,} ceramic structures from elasticity endpoint ...')
            found={}
            for i in range(0,len(missing),100):
                batch=missing[i:i+100]
                elastic=mpr.materials.elasticity.search(material_ids=batch,fields=['material_id','bulk_modulus','deprecated'])
                for e in elastic:
                    if getattr(e,'deprecated',False): continue
                    k=read_vrh(getattr(e,'bulk_modulus',None))
                    if math.isfinite(k):
                        mid=str(e.material_id)
                        found.setdefault(mid,set()).add(k)
                print(f'  {min(i+100,len(missing)):,}/{len(missing):,} IDs checked')
            # If the endpoint contains conflicting numerical records, leave unresolved rather than choose arbitrarily.
            unique={mid:next(iter(v)) for mid,v in found.items() if len(v)==1}
            mapped=raw.material_id.map(unique)
            take=scope & raw.K.isna() & mapped.notna()
            raw.loc[take,'K']=mapped[take]
            raw.loc[take,'K_source']='elasticity'
            print(f'Elasticity fallback recovered: {take.sum():,}')
        good=raw.loc[scope,'K'].notna().sum()
        print(f'Ceramic K present: {good:,}/{scope.sum():,}')
        if not good:
            raise RuntimeError('No ceramic K values retrieved; API schema/data problem. No PPT generated. Inspect bulk_modulus fields before screening.')
        try: db=str(mpr.get_database_version())
        except Exception: db='not available'
    del key
    return raw, {'retrieved_utc':datetime.now(timezone.utc).isoformat(),'database_version':db,'mp_api_version':version('mp-api'),'query':{'has_props':['elasticity'],'num_elements':[2,3],'fields':FIELDS,'elasticity_fallback':'material_id batches for missing ceramic K'},'K_source_counts_ceramic':raw.loc[scope,'K_source'].value_counts().to_dict(),'framework_elements':sorted(FRAMEWORK),'criteria':dict(ehull_max=LIMITS[0],density_max=LIMITS[1],K_min=LIMITS[2],K_valid_max_exclusive=500)}


def filter_data(raw):
    raw=raw.drop_duplicates('material_id').copy()
    n0=raw[raw.family.notna()].copy()
    valid=n0[n0[['ehull','density','K']].notna().all(axis=1)&(n0.ehull>=0)&(n0.density>0)&(n0.K>0)&(n0.K<500)].copy()
    valid['K_over_rho']=valid.K/valid.density
    stable=valid[valid.ehull<=LIMITS[0]].copy()
    light=stable[stable.density<=LIMITS[1]].copy()
    final=light[light.K>=LIMITS[2]].copy()
    # Keep structure IDs in all counts. For presentation choose best K/rho per formula.
    final=final.sort_values(['K_over_rho','ehull','material_id'],ascending=[False,True,True])
    unique=final.drop_duplicates('formula').copy()
    refs=valid[valid.formula.isin(REFERENCES)].sort_values(['ehull','material_id']).drop_duplicates('formula').copy()
    refs['passes']=((refs.ehull<=LIMITS[0])&(refs.density<=LIMITS[1])&(refs.K>=LIMITS[2]))
    sens=[]
    for h in (0,0.025,0.05,0.10):
        for rho in (3.5,4.0,4.5):
            sub=valid[(valid.ehull<=h)&(valid.density<=rho)&(valid.K>=150)]
            sens.append({'ehull_max':h,'density_max':rho,'K_min':150,'count':len(sub)})
    counts={'API':len(raw),'Ceramic scope':len(n0),'Valid data':len(valid),'Stable':len(stable),'Lightweight':len(light),'High K':len(final),'Distinct formulas':len(unique)}
    return valid,final,unique,refs,pd.DataFrame(sens),counts


def charts(out,valid,final,unique,refs,sens,counts):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','axes.facecolor':'white','axes.labelcolor':'#183447','xtick.color':'#183447','ytick.color':'#183447'})
    def save(fig,name): fig.tight_layout(); fig.savefig(out/name,dpi=180,bbox_inches='tight'); plt.close(fig)
    labels=['Ceramic scope','Valid data','Stable','Lightweight','High K']; vals=[counts[k] for k in labels]
    fig,ax=plt.subplots(figsize=(10,4.1)); bars=ax.bar(labels,vals,color='#315B7D'); ax.bar_label(bars,fmt='%d',padding=4); ax.set_ylim(0,max(vals+[1])*1.18); ax.set_ylabel('MP structure entries'); ax.grid(axis='y',alpha=.15); save(fig,'funnel.png')
    fig,ax=plt.subplots(figsize=(9,4.7)); ax.scatter(valid.density,valid.K,s=9,c='#B7C7CD',alpha=.35,label='Valid ceramic entries'); ax.scatter(final.density,final.K,s=19,c='#13867F',alpha=.8,label='All criteria passed'); ax.axvline(4,color='#B46B34',ls='--'); ax.axhline(150,color='#B46B34',ls='--'); ax.scatter(refs.density,refs.K,c='#B46B34',marker='D',s=36,label='Known ceramics');
    for _,r in refs.iterrows(): ax.annotate(r.formula,(r.density,r.K),xytext=(4,4),textcoords='offset points',fontsize=9)
    ax.set(xlabel='Density (g/cm³)',ylabel='Bulk modulus K_VRH (GPa)'); ax.legend(loc='best',fontsize=9); ax.grid(alpha=.12); save(fig,'property_map.png')
    fig,ax=plt.subplots(figsize=(9,4.6)); top=unique.head(8).iloc[::-1]; bars=ax.barh(top.formula,top.K_over_rho,color='#315B7D'); ax.bar_label(bars,fmt='%.1f',padding=4); ax.set_xlim(0,max(top.K_over_rho.max() if len(top) else 1,1)*1.2); ax.set_xlabel('K / density (GPa cm³/g)');
    if not len(top): ax.text(.5,.5,'No candidates passed',transform=ax.transAxes,ha='center')
    save(fig,'ranking.png')
    fig,ax=plt.subplots(figsize=(6.4,3.8)); p=sens.pivot(index='ehull_max',columns='density_max',values='count'); im=ax.imshow(p.values,cmap='YlGnBu',aspect='auto'); ax.set_xticks(range(len(p.columns)),[str(x) for x in p.columns]); ax.set_yticks(range(len(p.index)),[str(x) for x in p.index]); ax.set_xlabel('Density limit (g/cm³)'); ax.set_ylabel('E_hull limit (eV/atom)');
    for i in range(len(p.index)):
        for j in range(len(p.columns)): ax.text(j,i,str(p.iloc[i,j]),ha='center',va='center',color='white' if p.iloc[i,j]>p.values.max()*.6 and p.values.max()>0 else '#183447')
    save(fig,'sensitivity.png')


def run(out='ceramic_results', raw_csv=None):
    """Query MP with a private key, or rerun the same filters on a saved raw.csv."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    if raw_csv:
        raw = pd.read_csv(raw_csv)
        raw['family'] = raw['elements'].map(lambda e: family(str(e).split()))
        meta = {'input': str(raw_csv), 'mode': 'offline CSV re-analysis'}
    else:
        raw, meta = fetch()
    valid, final, unique, refs, sens, counts = filter_data(raw)
    if not len(valid):
        raise RuntimeError('No valid ceramic records; check K retrieval and CSV.')
    from pymatgen.core import Composition
    if len(unique):
        r = unique.iloc[0]; c = Composition(r.formula)
        mass = float(c.weight) / c.num_atoms * r.nsites
        density_calc = mass / (6.02214076e23 * r.volume * 1e-24)
        meta['density_check'] = {'material_id': r.material_id, 'calculated_g_cm3': density_calc, 'MP_g_cm3': float(r.density), 'relative_error_percent': abs(density_calc-r.density)/r.density*100}
    for name, df in [('raw',raw),('valid_ceramics',valid),('passed_structures',final),('ranked_formulas',unique),('reference_materials',refs),('sensitivity',sens)]:
        df.to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig')
    meta['counts']=counts
    (out/'metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    charts(out,valid,final,unique,refs,sens,counts)
    print(json.dumps(counts,indent=2)); print(unique.head(10).to_string(index=False))
    return out

if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description='Ceramic screening with Materials Project')
    p.add_argument('--out', default='ceramic_results')
    p.add_argument('--raw-csv', default=None, help='Optional saved MP raw.csv for offline re-analysis')
    args = p.parse_args()
    run(args.out, args.raw_csv)
