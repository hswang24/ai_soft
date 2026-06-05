// #include <cuda_runtime.h>
#define len=1000
int main()
{
    size_t N=1024*sizeof(int);
    int *ha,*hb,*hc;
    ha=(int*)malloc(N);
    hb=(int*)malloc(N);
    hc=(int*)malloc(N);
    
    int *da,*db,*dc;
    cudaMalloc(&da,N);
    cudaMalloc(&db,N);
    cudaMalloc(&dc,N);

    cudaMemcpy(da,ha,N,cudaMemcpyHostToDevice);
    cudaMemcpy(db,hb,N,cudaMemcpyHostToDevice);


__global__ void fucc(*da,*db,*dc){
        int i=blockIdx*blockDim+threadIdx;
        if(i<len){
            dc[i]=db[i]*da[i];
        }
    }
    int blockDim=200;
    int blocks=(len-1+blockDim)/blockDim;
    fucc<<<blockDim,blocks>>>(da,db,dc)


    cudaMemcpy(hc,dc,N,cudaMemcpyHostToDevice);


}