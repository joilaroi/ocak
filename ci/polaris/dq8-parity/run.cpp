// Minimal Vulkan compute runner (own code). run SPV gx gy gz PCFILE OUTBIND OUTFILE BUF0 BUF1 ...
// STATS=1: only create the pipeline and print driver executable statistics.
#include <vulkan/vulkan.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
#define CK(x) do{VkResult r_=(x); if(r_){fprintf(stderr,"vk %d line %d\n",r_,__LINE__);exit(2);}}while(0)
static std::vector<char> slurp(const char*p){FILE*f=fopen(p,"rb");if(!f){perror(p);exit(2);}std::vector<char>v;char b[65536];size_t n;while((n=fread(b,1,sizeof b,f)))v.insert(v.end(),b,b+n);fclose(f);return v;}
int main(int c,char**v){
 if(c<9)return 1; bool stats=getenv("STATS");
 VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};ai.apiVersion=VK_API_VERSION_1_3;
 VkInstanceCreateInfo ic{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};ic.pApplicationInfo=&ai;VkInstance in;CK(vkCreateInstance(&ic,0,&in));
 uint32_t n=1;VkPhysicalDevice pd;vkEnumeratePhysicalDevices(in,&n,&pd);if(!n)return 3;
 VkPhysicalDeviceProperties pp;vkGetPhysicalDeviceProperties(pd,&pp);fprintf(stderr,"device: %s\n",pp.deviceName);
 VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR ex{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};
 VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,&f13};
 VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,&f12};VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,&f11};
 if(stats)f13.pNext=&ex; vkGetPhysicalDeviceFeatures2(pd,&f2); f2.features.robustBufferAccess=0;
 float pr=1;VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};q.queueCount=1;q.pQueuePriorities=&pr;
 const char*e[]={"VK_KHR_pipeline_executable_properties"};
 VkDeviceCreateInfo dc{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,&f2};dc.queueCreateInfoCount=1;dc.pQueueCreateInfos=&q;if(stats){dc.enabledExtensionCount=1;dc.ppEnabledExtensionNames=e;}
 VkDevice d;CK(vkCreateDevice(pd,&dc,0,&d));
 int nb=c-8;std::vector<std::vector<char>>data;for(int i=0;i<nb;i++)data.push_back(slurp(v[8+i]));
 std::vector<VkDescriptorSetLayoutBinding>lb;for(int i=0;i<nb;i++)lb.push_back({(uint32_t)i,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,0});
 VkDescriptorSetLayoutCreateInfo lc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};lc.bindingCount=nb;lc.pBindings=lb.data();VkDescriptorSetLayout sl;CK(vkCreateDescriptorSetLayout(d,&lc,0,&sl));
 auto pc=slurp(v[5]);VkPushConstantRange rg{VK_SHADER_STAGE_COMPUTE_BIT,0,(uint32_t)pc.size()};
 VkPipelineLayoutCreateInfo plc{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};plc.setLayoutCount=1;plc.pSetLayouts=&sl;plc.pushConstantRangeCount=1;plc.pPushConstantRanges=&rg;VkPipelineLayout pl;CK(vkCreatePipelineLayout(d,&plc,0,&pl));
 auto code=slurp(v[1]);VkShaderModuleCreateInfo mc{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};mc.codeSize=code.size();mc.pCode=(uint32_t*)code.data();VkShaderModule m;CK(vkCreateShaderModule(d,&mc,0,&m));
 VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};if(stats)cp.flags=VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;cp.layout=pl;
 cp.stage={VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};cp.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;cp.stage.module=m;cp.stage.pName="main";VkPipeline p;CK(vkCreateComputePipelines(d,0,1,&cp,0,&p));
 if(stats){auto g=(PFN_vkGetPipelineExecutableStatisticsKHR)vkGetDeviceProcAddr(d,"vkGetPipelineExecutableStatisticsKHR");
  VkPipelineExecutableInfoKHR ei{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR};ei.pipeline=p;uint32_t k=0;g(d,&ei,&k,0);std::vector<VkPipelineExecutableStatisticKHR>s(k,{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});g(d,&ei,&k,s.data());
  for(auto&x:s)printf("%s=%llu;",x.name,x.format==VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR?(unsigned long long)x.value.f64:(unsigned long long)x.value.u64);puts("");return 0;}
 VkPhysicalDeviceMemoryProperties mp;vkGetPhysicalDeviceMemoryProperties(pd,&mp);
 std::vector<VkBuffer>bu(nb);std::vector<void*>map(nb);
 VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,(uint32_t)nb};VkDescriptorPoolCreateInfo dpc{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};dpc.maxSets=1;dpc.poolSizeCount=1;dpc.pPoolSizes=&ps;VkDescriptorPool dp;CK(vkCreateDescriptorPool(d,&dpc,0,&dp));
 VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,0,dp,1,&sl};VkDescriptorSet ds;CK(vkAllocateDescriptorSets(d,&da,&ds));
 for(int i=0;i<nb;i++){VkBufferCreateInfo b{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};b.size=(data[i].size()+19)&~3ull;b.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;CK(vkCreateBuffer(d,&b,0,&bu[i]));
  VkMemoryRequirements mr;vkGetBufferMemoryRequirements(d,bu[i],&mr);uint32_t t=0;for(;t<mp.memoryTypeCount;t++)if((mr.memoryTypeBits>>t&1)&&(mp.memoryTypes[t].propertyFlags&6)==6)break;
  VkMemoryAllocateInfo al{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,0,mr.size,t};VkDeviceMemory me;CK(vkAllocateMemory(d,&al,0,&me));vkBindBufferMemory(d,bu[i],me,0);CK(vkMapMemory(d,me,0,VK_WHOLE_SIZE,0,&map[i]));
  memset(map[i],0,b.size);memcpy(map[i],data[i].data(),data[i].size());
  VkDescriptorBufferInfo bi{bu[i],0,VK_WHOLE_SIZE};VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,0,ds,(uint32_t)i,0,1,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,0,&bi};vkUpdateDescriptorSets(d,1,&w,0,0);}
 VkQueue qu;vkGetDeviceQueue(d,0,0,&qu);VkCommandPoolCreateInfo cpc{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};VkCommandPool co;CK(vkCreateCommandPool(d,&cpc,0,&co));
 VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,0,co,VK_COMMAND_BUFFER_LEVEL_PRIMARY,1};VkCommandBuffer cb;CK(vkAllocateCommandBuffers(d,&ca,&cb));
 VkCommandBufferBeginInfo bg{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};vkBeginCommandBuffer(cb,&bg);vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,p);vkCmdBindDescriptorSets(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pl,0,1,&ds,0,0);
 vkCmdPushConstants(cb,pl,VK_SHADER_STAGE_COMPUTE_BIT,0,pc.size(),pc.data());vkCmdDispatch(cb,atoi(v[2]),atoi(v[3]),atoi(v[4]));vkEndCommandBuffer(cb);
 VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};si.commandBufferCount=1;si.pCommandBuffers=&cb;CK(vkQueueSubmit(qu,1,&si,0));CK(vkQueueWaitIdle(qu));
 int o=atoi(v[6]);FILE*f=fopen(v[7],"wb");fwrite(map[o],1,data[o].size(),f);fclose(f);return 0;}
