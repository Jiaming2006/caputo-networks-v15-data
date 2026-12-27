from experiment import *
if __name__=='__main__':
    cases=[('extended',law,k,z,1,0) for k in (22,24) for law in 'BACD' for z in (-1,0,1)]
    results=[];nodes=[];blocks=[]
    with ProcessPoolExecutor(max_workers=min(3,int(os.getenv("NPROC","2")))) as pool:
        for item,u,b in pool.map(one,cases):
            results.append(item);nodes.extend(u);blocks.extend(b)
            print(item['tag'],item['Enorm'],item['Z'],item['nstar'],item['refine_peak_delta'],flush=True)
    write_dic('extended',results)
    for suffix,values in [('nodes',nodes),('blocks',blocks)]:
        with (data/(suffix+'.csv')).open() as f:cols=next(csv.reader(f))
        write_rows('extended_'+suffix,cols,values)
