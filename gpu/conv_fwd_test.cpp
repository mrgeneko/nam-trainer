// Standalone test: Vulkan dilated causal convolution forward vs a CPU reference (same math as kern.h conv()).
// Usage: conv_fwd_test <path/to/conv_fwd.spv>
#include <vulkan/vulkan.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define VK(call)                                                                  \
	do {                                                                          \
		VkResult r_ = (call);                                                     \
		if (r_ != VK_SUCCESS) {                                                   \
			std::fprintf(stderr, "%s failed: %d (line %d)\n", #call, r_, __LINE__); \
			std::exit(2);                                                         \
		}                                                                         \
	} while (0)

struct Ctx {
	VkInstance inst;
	VkPhysicalDevice phys;
	VkDevice dev;
	VkQueue queue;
	uint32_t qf;
	VkPhysicalDeviceMemoryProperties mem;
	VkCommandPool pool;
	VkDescriptorSetLayout dsl;
	VkPipelineLayout pl;
	VkShaderModule sm;
	VkPipeline pipe;
	VkDescriptorPool dp;
};

static uint32_t findMem(const Ctx& c, uint32_t bits) {
	const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
	for (uint32_t i = 0; i < c.mem.memoryTypeCount; i++)
		if ((bits & (1u << i)) && (c.mem.memoryTypes[i].propertyFlags & want) == want) return i;
	std::fprintf(stderr, "no host-visible memory type\n");
	std::exit(2);
}

struct Buf {
	VkBuffer b;
	VkDeviceMemory m;
	VkDeviceSize size;
};

static Buf makeBuf(const Ctx& c, size_t bytes) {
	Buf out{};
	out.size = bytes;
	VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
	bi.size = bytes;
	bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
	bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	VK(vkCreateBuffer(c.dev, &bi, nullptr, &out.b));
	VkMemoryRequirements req;
	vkGetBufferMemoryRequirements(c.dev, out.b, &req);
	VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
	ai.allocationSize = req.size;
	ai.memoryTypeIndex = findMem(c, req.memoryTypeBits);
	VK(vkAllocateMemory(c.dev, &ai, nullptr, &out.m));
	VK(vkBindBufferMemory(c.dev, out.b, out.m, 0));
	return out;
}

static void upload(const Ctx& c, const Buf& b, const float* src, size_t count) {
	void* p;
	VK(vkMapMemory(c.dev, b.m, 0, count * sizeof(float), 0, &p));
	std::memcpy(p, src, count * sizeof(float));
	vkUnmapMemory(c.dev, b.m);
}

static void download(const Ctx& c, const Buf& b, float* dst, size_t count) {
	void* p;
	VK(vkMapMemory(c.dev, b.m, 0, count * sizeof(float), 0, &p));
	std::memcpy(dst, p, count * sizeof(float));
	vkUnmapMemory(c.dev, b.m);
}

static void destroyBuf(const Ctx& c, Buf& b) {
	vkDestroyBuffer(c.dev, b.b, nullptr);
	vkFreeMemory(c.dev, b.m, nullptr);
}

struct Push {
	uint32_t n, dil, K, C;
};

// Runs one convolution on the GPU. Returns the wall time of submit+wait in seconds.
static double runConv(const Ctx& c, const std::vector<float>& x, const std::vector<float>& w, const std::vector<float>& bias,
                      uint32_t n, uint32_t dil, uint32_t K, uint32_t C, std::vector<float>& out) {
	Buf bx = makeBuf(c, x.size() * sizeof(float));
	Buf bw = makeBuf(c, w.size() * sizeof(float));
	Buf bb = makeBuf(c, bias.size() * sizeof(float));
	Buf bo = makeBuf(c, static_cast<size_t>(n) * C * sizeof(float));
	upload(c, bx, x.data(), x.size());
	upload(c, bw, w.data(), w.size());
	upload(c, bb, bias.data(), bias.size());

	VkDescriptorSetAllocateInfo dsa{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
	dsa.descriptorPool = c.dp;
	dsa.descriptorSetCount = 1;
	dsa.pSetLayouts = &c.dsl;
	VkDescriptorSet ds;
	VK(vkAllocateDescriptorSets(c.dev, &dsa, &ds));
	Buf* bufs[4] = {&bx, &bw, &bb, &bo};
	VkDescriptorBufferInfo infos[4];
	VkWriteDescriptorSet writes[4];
	for (int i = 0; i < 4; i++) {
		infos[i] = {bufs[i]->b, 0, VK_WHOLE_SIZE};
		writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
		writes[i].dstSet = ds;
		writes[i].dstBinding = i;
		writes[i].descriptorCount = 1;
		writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
		writes[i].pBufferInfo = &infos[i];
	}
	vkUpdateDescriptorSets(c.dev, 4, writes, 0, nullptr);

	VkCommandBufferAllocateInfo cba{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
	cba.commandPool = c.pool;
	cba.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
	cba.commandBufferCount = 1;
	VkCommandBuffer cb;
	VK(vkAllocateCommandBuffers(c.dev, &cba, &cb));
	VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
	bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	VK(vkBeginCommandBuffer(cb, &bi));
	vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, c.pipe);
	vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, c.pl, 0, 1, &ds, 0, nullptr);
	Push pc{n, dil, K, C};
	vkCmdPushConstants(cb, c.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
	uint32_t groups = (n * C + 63) / 64;
	vkCmdDispatch(cb, groups, 1, 1);
	VK(vkEndCommandBuffer(cb));

	VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
	VkFence fence;
	VK(vkCreateFence(c.dev, &fi, nullptr, &fence));
	VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
	si.commandBufferCount = 1;
	si.pCommandBuffers = &cb;
	auto t0 = std::chrono::steady_clock::now();
	VK(vkQueueSubmit(c.queue, 1, &si, fence));
	VK(vkWaitForFences(c.dev, 1, &fence, VK_TRUE, UINT64_MAX));
	double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

	out.resize(static_cast<size_t>(n) * C);
	download(c, bo, out.data(), out.size());

	vkDestroyFence(c.dev, fence, nullptr);
	vkFreeCommandBuffers(c.dev, c.pool, 1, &cb);
	vkFreeDescriptorSets(c.dev, c.dp, 1, &ds);
	destroyBuf(c, bx);
	destroyBuf(c, bw);
	destroyBuf(c, bb);
	destroyBuf(c, bo);
	return secs;
}

// CPU reference: the same loops as kern.h conv()'s tail path.
static void refConv(const std::vector<float>& x, const std::vector<float>& w, const std::vector<float>& bias, uint32_t n,
                    uint32_t dil, uint32_t K, uint32_t C, std::vector<float>& out) {
	out.assign(static_cast<size_t>(n) * C, 0.f);
	for (uint32_t t = 0; t < n; t++)
		for (uint32_t i = 0; i < C; i++) {
			float a = bias[i];
			for (uint32_t k = 0; k < K; k++)
				for (uint32_t j = 0; j < C; j++) a += w[(k * C + j) * C + i] * x[(t + k * dil) * C + j];
			out[t * C + i] = a;
		}
}

int main(int argc, char** argv) {
	if (argc < 2) {
		std::fprintf(stderr, "usage: %s conv_fwd.spv\n", argv[0]);
		return 2;
	}
	// load SPIR-V
	FILE* f = std::fopen(argv[1], "rb");
	if (!f) {
		std::fprintf(stderr, "cannot open %s\n", argv[1]);
		return 2;
	}
	std::fseek(f, 0, SEEK_END);
	long sz = std::ftell(f);
	std::fseek(f, 0, SEEK_SET);
	std::vector<uint32_t> spv(sz / 4);
	if (std::fread(spv.data(), 1, sz, f) != static_cast<size_t>(sz)) return 2;
	std::fclose(f);

	Ctx c{};
	VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
	app.apiVersion = VK_API_VERSION_1_0;
	app.pApplicationName = "conv_fwd_test";
	VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
	ici.pApplicationInfo = &app;
	VK(vkCreateInstance(&ici, nullptr, &c.inst));

	uint32_t ndev = 0;
	VK(vkEnumeratePhysicalDevices(c.inst, &ndev, nullptr));
	if (!ndev) {
		std::fprintf(stderr, "no Vulkan device\n");
		return 2;
	}
	std::vector<VkPhysicalDevice> devs(ndev);
	VK(vkEnumeratePhysicalDevices(c.inst, &ndev, devs.data()));
	c.phys = devs[0];
	VkPhysicalDeviceProperties props;
	vkGetPhysicalDeviceProperties(c.phys, &props);
	std::printf("device: %s\n", props.deviceName);
	vkGetPhysicalDeviceMemoryProperties(c.phys, &c.mem);

	uint32_t nq = 0;
	vkGetPhysicalDeviceQueueFamilyProperties(c.phys, &nq, nullptr);
	std::vector<VkQueueFamilyProperties> qfs(nq);
	vkGetPhysicalDeviceQueueFamilyProperties(c.phys, &nq, qfs.data());
	c.qf = UINT32_MAX;
	for (uint32_t i = 0; i < nq; i++)
		if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
			c.qf = i;
			break;
		}
	if (c.qf == UINT32_MAX) {
		std::fprintf(stderr, "no compute queue\n");
		return 2;
	}
	float prio = 1.f;
	VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
	qci.queueFamilyIndex = c.qf;
	qci.queueCount = 1;
	qci.pQueuePriorities = &prio;
	VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
	dci.queueCreateInfoCount = 1;
	dci.pQueueCreateInfos = &qci;
	VK(vkCreateDevice(c.phys, &dci, nullptr, &c.dev));
	vkGetDeviceQueue(c.dev, c.qf, 0, &c.queue);

	VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
	cpi.queueFamilyIndex = c.qf;
	cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
	VK(vkCreateCommandPool(c.dev, &cpi, nullptr, &c.pool));

	VkDescriptorSetLayoutBinding binds[4];
	for (uint32_t i = 0; i < 4; i++) binds[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
	VkDescriptorSetLayoutCreateInfo dsli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
	dsli.bindingCount = 4;
	dsli.pBindings = binds;
	VK(vkCreateDescriptorSetLayout(c.dev, &dsli, nullptr, &c.dsl));
	VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push)};
	VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
	pli.setLayoutCount = 1;
	pli.pSetLayouts = &c.dsl;
	pli.pushConstantRangeCount = 1;
	pli.pPushConstantRanges = &pcr;
	VK(vkCreatePipelineLayout(c.dev, &pli, nullptr, &c.pl));
	VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
	smi.codeSize = spv.size() * 4;
	smi.pCode = spv.data();
	VK(vkCreateShaderModule(c.dev, &smi, nullptr, &c.sm));
	VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
	cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
	cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
	cpci.stage.module = c.sm;
	cpci.stage.pName = "main";
	cpci.layout = c.pl;
	VK(vkCreateComputePipelines(c.dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &c.pipe));
	VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4 * 64};
	VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
	dpci.maxSets = 64;
	dpci.poolSizeCount = 1;
	dpci.pPoolSizes = &dps;
	dpci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
	VK(vkCreateDescriptorPool(c.dev, &dpci, nullptr, &c.dp));

	// cases: the Mark V shapes (C=8, kernels 6 and 15) at several dilations and lengths
	struct Case {
		uint32_t n, dil, K;
	};
	const Case cases[] = {{1, 1, 6}, {64, 1, 6}, {1000, 3, 6}, {1000, 239, 6}, {4096, 101, 15}, {4096, 13, 15}};
	const uint32_t C = 8;
	std::mt19937 rng(1234);
	std::uniform_real_distribution<float> U(-1.f, 1.f);
	int failures = 0;
	double worst = 0;
	for (const Case& cs : cases) {
		const size_t xlen = static_cast<size_t>(cs.n + (cs.K - 1) * cs.dil) * C;
		std::vector<float> x(xlen), w(static_cast<size_t>(cs.K) * C * C), bias(C), ref, got;
		for (auto& v : x) v = U(rng);
		for (auto& v : w) v = U(rng) * 0.3f;
		for (auto& v : bias) v = U(rng) * 0.1f;
		refConv(x, w, bias, cs.n, cs.dil, cs.K, C, ref);
		const double secs = runConv(c, x, w, bias, cs.n, cs.dil, cs.K, C, got);
		double maxErr = 0;
		for (size_t i = 0; i < ref.size(); i++) maxErr = std::fmax(maxErr, std::fabs(ref[i] - got[i]));
		double refMag = 0;
		for (float v : ref) refMag = std::fmax(refMag, std::fabs(v));
		if (refMag < 0.05) {
			std::printf("reference too small to test (max %.3e)\n", refMag);
			failures++;
		}
		worst = std::fmax(worst, maxErr);
		const bool ok = maxErr < 1e-4;
		if (!ok) failures++;
		std::printf("n=%5u dil=%4u K=%2u  max|err|=%.3e  wall=%.4f s  %s\n", cs.n, cs.dil, cs.K, maxErr, secs,
		            ok ? "OK" : "FAIL");
	}

	vkDestroyPipeline(c.dev, c.pipe, nullptr);
	vkDestroyShaderModule(c.dev, c.sm, nullptr);
	vkDestroyPipelineLayout(c.dev, c.pl, nullptr);
	vkDestroyDescriptorPool(c.dev, c.dp, nullptr);
	vkDestroyDescriptorSetLayout(c.dev, c.dsl, nullptr);
	vkDestroyCommandPool(c.dev, c.pool, nullptr);
	vkDestroyDevice(c.dev, nullptr);
	vkDestroyInstance(c.inst, nullptr);
	std::printf("worst max|err| = %.3e  %s\n", worst, failures ? "FAILED" : "PASSED");
	return failures ? 1 : 0;
}
