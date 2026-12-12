import numpy as np

def local_projection(track,lengths,arc,t,xyz):
    end=min(arc[-1],arc[t]+1.)
    inds=np.arange(t,min(len(lengths),int(np.searchsorted(arc,end,side='left'))))
    inds=inds[lengths[inds]>1.e-8]
    if not len(inds):
        return np.broadcast_to(track[t],xyz.shape),np.full(len(xyz),arc[t])
    dirs=(track[inds+1]-track[inds])/lengths[inds,None]
    rel=xyz[:,None,:]-track[inds]
    along=np.clip(np.einsum('ijk,jk->ij',rel,dirs),0,np.minimum(lengths[inds],end-arc[inds]))
    pts=track[inds]+along[:,:,None]*dirs
    square=np.sum((xyz[:,None,:]-pts)**2,axis=2)
    # If the route folds back onto itself, take the earliest equal projection.
    first=np.argmax(square<=square.min(axis=1)[:,None]+1.e-12,axis=1)
    ix=np.arange(len(xyz))
    return pts[ix,first],arc[inds[first]]+along[ix,first]
