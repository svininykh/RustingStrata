#include "llama.h"
#include <cstdio>
#include <vector>
#include <algorithm>
#include <cstring>
int main(int argc, char **argv) {
 if (argc != 3) return 2;
 llama_backend_init(); auto mp = llama_model_default_params(); mp.n_gpu_layers = 0; mp.use_extra_bufts = false;
 auto *m = llama_model_load_from_file(argv[1], mp); if (!m) return 3;
 auto *v = llama_model_get_vocab(m); const char *prompt = "Hello";
 std::vector<llama_token> tokens(64); int n = llama_tokenize(v, prompt, std::strlen(prompt), tokens.data(), tokens.size(), false, false);
 if(n<=0) return 4; tokens.resize(n); std::printf("input_ids"); for(auto x:tokens) std::printf(" %d", x); std::printf("\n");
 auto cp=llama_context_default_params(); cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED; cp.n_ctx=128; cp.n_batch=64; cp.n_threads=2; cp.n_threads_batch=2; cp.type_k=GGML_TYPE_F32; cp.type_v=GGML_TYPE_F32;
 auto *ctx=llama_init_from_model(m,cp); if(!ctx)return 5;
 FILE *out=std::fopen(argv[2],"wb"); if(!out)return 6;
 for(auto t:tokens) { auto b=llama_batch_get_one(&t,1); if(llama_decode(ctx,b))return 7; }
 int nv=llama_vocab_n_tokens(v);
 for(int j=0;j<4;j++) { const float *l=llama_get_logits_ith(ctx,-1); if(!l)return 8; if(std::fwrite(l,sizeof(float),nv,out)!=(size_t)nv)return 9;
  int next=std::max_element(l,l+nv)-l; std::printf("greedy_%d %d\n",j,next);
  if(j<3) { llama_token t=next; auto b=llama_batch_get_one(&t,1); if(llama_decode(ctx,b))return 10; }
 }
 std::fclose(out); llama_free(ctx); llama_model_free(m); llama_backend_free(); return 0;
}
