// Minimal Vulkan compute helpers for the standalone GPU tests (storage buffers, one descriptor set, push constants).
#pragma once
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#define VK(call)                                                                    \
	do {                                                                            \
		VkResult r_ = (call);                                                       \
		if (r_ != VK_SUCCESS) {                                                     \
			std::fprintf(stderr, "%s failed: %d (line %d)\n", #call, r_, __LINE__); \
			std::exit(2);                                                           \
		}                                                                           \
	} while (0)

namespace vku {

struct Ctx {
	VkInstance inst{};
	VkDevice dev{};
	VkQueue queue{};
	VkCommandPool pool{};
	VkDescriptorPool dpool{};
	VkPhysicalDeviceMemoryProperties mem{};
	VkDeviceSize storageAlign = 256; // minStorageBufferOffsetAlignment of the device (at most 256 by the specification)
	VkPhysicalDevice phys{};
	bool budgetExt = false; // VK_EXT_memory_budget is enabled
	VkDeviceSize maxBuf = ~VkDeviceSize(0); // the largest buffer the device addresses correctly (see makeBufUsage)
	bool portability = false; // the device is a portability-subset one (MoltenVK)
	mutable VkDeviceSize devUsed = 0; // bytes of device-local memory allocated by this program (makeBufUsage)
	std::vector<VkCommandBuffer> spare;
};

struct Buf {
	VkBuffer b{};
	VkDeviceMemory m{};
	VkDeviceSize devBytes = 0; // device-local bytes this buffer holds (released by destroy)
};

struct Pipe {
	VkDescriptorSetLayout dsl{};
	VkPipelineLayout pl{};
	VkShaderModule sm{};
	VkPipeline p{};
	uint32_t nbind = 0;
};

inline std::vector<uint32_t> loadSpv(const char* path) {
	FILE* f = std::fopen(path, "rb");
	if (!f) {
		std::fprintf(stderr, "cannot open %s\n", path);
		std::exit(2);
	}
	std::fseek(f, 0, SEEK_END);
	long sz = std::ftell(f);
	std::fseek(f, 0, SEEK_SET);
	std::vector<uint32_t> v(sz / 4);
	if (std::fread(v.data(), 1, sz, f) != static_cast<size_t>(sz)) std::exit(2);
	std::fclose(f);
	return v;
}

// Creates the instance, the first physical device with a compute queue, and the shared pools.
inline void init(Ctx& c) {
	VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
	app.apiVersion = VK_API_VERSION_1_2; // the shaders are SPIR-V for Vulkan 1.2 and use subgroup operations
	VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
	ici.pApplicationInfo = &app;
	// MoltenVK (macOS) is a portability-subset driver: the loader lists it only for an instance that asks for portability
	// enumeration
	std::vector<const char*> instExts;
	{
		uint32_t ne = 0;
		vkEnumerateInstanceExtensionProperties(nullptr, &ne, nullptr);
		std::vector<VkExtensionProperties> exts(ne);
		vkEnumerateInstanceExtensionProperties(nullptr, &ne, exts.data());
		for (const VkExtensionProperties& e : exts)
			if (std::strcmp(e.extensionName, "VK_KHR_portability_enumeration") == 0) {
				instExts.push_back("VK_KHR_portability_enumeration");
				ici.flags |= 0x00000001; // VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR
			}
	}
	ici.enabledExtensionCount = static_cast<uint32_t>(instExts.size());
	ici.ppEnabledExtensionNames = instExts.data();
	VK(vkCreateInstance(&ici, nullptr, &c.inst));
	uint32_t ndev = 0;
	VK(vkEnumeratePhysicalDevices(c.inst, &ndev, nullptr));
	if (!ndev) {
		std::fprintf(stderr, "no Vulkan device\n");
		std::exit(2);
	}
	std::vector<VkPhysicalDevice> devs(ndev);
	VK(vkEnumeratePhysicalDevices(c.inst, &ndev, devs.data()));
	// prefer a discrete GPU (integrated ones are listed first on some systems); on a Mac with both MoltenVK and
	// KosmicKrisp installed (they list the same GPU), MoltenVK: the two are within a few percent of each other
	// (KosmicKrisp is up to 13% faster in fp16 at widths 3 to 6, MoltenVK 8% faster in fp32 at width 8), and MoltenVK
	// runs on more Macs and macOS versions. VK_ICD_FILENAMES (the loader's own setting) picks KosmicKrisp instead.
	VkPhysicalDevice phys = devs[0];
	bool haveDiscrete = false, haveMolten = false;
	for (VkPhysicalDevice d : devs) {
		VkPhysicalDeviceDriverProperties drv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
		VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
		p2.pNext = &drv;
		vkGetPhysicalDeviceProperties2(d, &p2);
		if (p2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU && !haveDiscrete) {
			phys = d;
			haveDiscrete = true;
		}
		if (!haveDiscrete && !haveMolten &&
		    (drv.driverID == VK_DRIVER_ID_MOLTENVK || std::strstr(drv.driverName, "MoltenVK"))) {
			phys = d;
			haveMolten = true;
		}
	}
	VkPhysicalDeviceSubgroupProperties sgp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
	VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
	props2.pNext = &sgp;
	vkGetPhysicalDeviceProperties2(phys, &props2);
	const VkPhysicalDeviceProperties& props = props2.properties;
	std::printf("device: %s\n", props.deviceName);
	// the reductions sum with subgroup arithmetic and size their shared memory for subgroups of 8 or more lanes
	if (props.apiVersion < VK_API_VERSION_1_2 || !(sgp.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) ||
	    !(sgp.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) || sgp.subgroupSize < 8)
		throw std::runtime_error(std::string(props.deviceName) +
		                         ": needs Vulkan 1.2 with subgroup arithmetic in compute shaders, subgroups of 8+ lanes");
	c.storageAlign = std::max<VkDeviceSize>(1, props.limits.minStorageBufferOffsetAlignment);
	{ // a storage buffer is addressed within maxStorageBufferRange and one memory allocation holds at most
		// maxMemoryAllocationSize: a larger buffer is not refused by every driver, and its part past the limit reads and
		// writes garbage
		VkPhysicalDeviceMaintenance3Properties m3{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES};
		VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
		p2.pNext = &m3;
		vkGetPhysicalDeviceProperties2(phys, &p2);
		c.maxBuf = std::min<VkDeviceSize>(props.limits.maxStorageBufferRange, m3.maxMemoryAllocationSize);
	}
	// PNAM_GPU_STORAGE_ALIGN=N (a power of two up to 256) raises it, to run the offset-shift path on a device whose own
	// limit is smaller (the tests do)
	if (const char* e = std::getenv("PNAM_GPU_STORAGE_ALIGN")) {
		const unsigned long v = std::strtoul(e, nullptr, 10);
		if (v >= 1 && v <= 256 && (v & (v - 1)) == 0) c.storageAlign = std::max<VkDeviceSize>(c.storageAlign, v);
	}
	vkGetPhysicalDeviceMemoryProperties(phys, &c.mem);
	c.phys = phys;
	{ // the memory budget of the heaps (what other programs and the desktop leave free), when the driver reports it
		uint32_t ne = 0;
		vkEnumerateDeviceExtensionProperties(phys, nullptr, &ne, nullptr);
		std::vector<VkExtensionProperties> exts(ne);
		vkEnumerateDeviceExtensionProperties(phys, nullptr, &ne, exts.data());
		for (const VkExtensionProperties& e : exts)
		{
			if (std::strcmp(e.extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) == 0) c.budgetExt = true;
			if (std::strcmp(e.extensionName, "VK_KHR_portability_subset") == 0) c.portability = true; // must be enabled when present
		}
	}
	uint32_t nq = 0;
	vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, nullptr);
	std::vector<VkQueueFamilyProperties> qfs(nq);
	vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, qfs.data());
	uint32_t qf = UINT32_MAX;
	for (uint32_t i = 0; i < nq; i++)
		if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
			qf = i;
			break;
		}
	float prio = 1.f;
	VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
	qci.queueFamilyIndex = qf;
	qci.queueCount = 1;
	qci.pQueuePriorities = &prio;
	VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
	std::vector<const char*> devExts;
	if (c.budgetExt) devExts.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
	if (c.portability) devExts.push_back("VK_KHR_portability_subset");
	dci.enabledExtensionCount = static_cast<uint32_t>(devExts.size());
	dci.ppEnabledExtensionNames = devExts.data();
	dci.queueCreateInfoCount = 1;
	dci.pQueueCreateInfos = &qci;
	VK(vkCreateDevice(phys, &dci, nullptr, &c.dev));
	vkGetDeviceQueue(c.dev, qf, 0, &c.queue);
	VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
	cpi.queueFamilyIndex = qf;
	cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
	VK(vkCreateCommandPool(c.dev, &cpi, nullptr, &c.pool));
	VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8192 * 8};
	VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
	dpci.maxSets = 8192;
	dpci.poolSizeCount = 1;
	dpci.pPoolSizes = &dps;
	dpci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
	VK(vkCreateDescriptorPool(c.dev, &dpci, nullptr, &c.dpool));
}

inline uint32_t findMem(const Ctx& c, uint32_t bits) {
	const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
	for (uint32_t i = 0; i < c.mem.memoryTypeCount; i++)
		if ((bits & (1u << i)) && (c.mem.memoryTypes[i].propertyFlags & want) == want) return i;
	std::fprintf(stderr, "no host-visible memory type\n");
	std::exit(2);
}

// memory type with all `want` flags among the types allowed by `bits`; UINT32_MAX if none
inline uint32_t findMemFlags(const Ctx& c, uint32_t bits, VkMemoryPropertyFlags want) {
	for (uint32_t i = 0; i < c.mem.memoryTypeCount; i++)
		if ((bits & (1u << i)) && (c.mem.memoryTypes[i].propertyFlags & want) == want) return i;
	return UINT32_MAX;
}

// buffer with the given usage; device-local when `deviceLocal`, else host-visible and coherent
// Bytes of device-local memory this program may still allocate: the largest device-local heap (less what other programs hold,
// with VK_EXT_memory_budget) minus what makeBufUsage has allocated so far. The same figure makeBufUsage checks.
inline VkDeviceSize freeDeviceBytes(const Ctx& c) {
	uint32_t best = UINT32_MAX;
	for (uint32_t i = 0; i < c.mem.memoryHeapCount; i++)
		if ((c.mem.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) &&
		    (best == UINT32_MAX || c.mem.memoryHeaps[i].size > c.mem.memoryHeaps[best].size))
			best = i;
	if (best == UINT32_MAX) return 0;
	VkDeviceSize heap = c.mem.memoryHeaps[best].size;
	if (c.budgetExt) {
		VkPhysicalDeviceMemoryBudgetPropertiesEXT bud{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
		VkPhysicalDeviceMemoryProperties2 mp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
		mp.pNext = &bud;
		vkGetPhysicalDeviceMemoryProperties2(c.phys, &mp);
		if (bud.heapBudget[best] > 0 && bud.heapBudget[best] < heap) heap = bud.heapBudget[best];
	}
	return heap > c.devUsed ? heap - c.devUsed : 0;
}

inline Buf makeBufUsage(const Ctx& c, size_t bytes, VkBufferUsageFlags usage, bool deviceLocal) {
	Buf out;
	if (bytes > c.maxBuf) {
		std::fprintf(stderr,
		             "Vulkan: a buffer of %llu MiB is larger than the device addresses (%llu MiB). The batch is too big for one "
		             "buffer: use a smaller --batch-size or --crop-len (the activations of a step grow with their product), "
		             "or --device cpu.\n",
		             static_cast<unsigned long long>(bytes >> 20), static_cast<unsigned long long>(c.maxBuf >> 20));
		std::exit(2);
	}
	VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
	bi.size = bytes;
	bi.usage = usage;
	bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	VK(vkCreateBuffer(c.dev, &bi, nullptr, &out.b));
	VkMemoryRequirements req;
	vkGetBufferMemoryRequirements(c.dev, out.b, &req);
	uint32_t type = UINT32_MAX;
	if (deviceLocal) type = findMemFlags(c, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
	if (type == UINT32_MAX)
		type = findMemFlags(c, req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
	if (type == UINT32_MAX) {
		std::fprintf(stderr, "no suitable memory type\n");
		std::exit(2);
	}
	if (c.mem.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) {
		// the driver would place a buffer that does not fit in the device's memory in system memory (a step then takes
		// ten times as long) or fail inside the allocation: stop here, with the sizes
		const uint32_t hi = c.mem.memoryTypes[type].heapIndex;
		VkDeviceSize heap = c.mem.memoryHeaps[hi].size;
		if (c.budgetExt) {
			VkPhysicalDeviceMemoryBudgetPropertiesEXT bud{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
			VkPhysicalDeviceMemoryProperties2 mp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
			mp.pNext = &bud;
			vkGetPhysicalDeviceMemoryProperties2(c.phys, &mp);
			// the budget is what this program may use in total: at most the heap, less what others hold
			if (bud.heapBudget[hi] > 0 && bud.heapBudget[hi] < heap) heap = bud.heapBudget[hi];
		}
		if (c.devUsed + req.size > heap) {
			std::fprintf(stderr,
			             "Vulkan: not enough device memory: this batch needs more than %llu MiB and the device has %llu MiB available. "
			             "Use a smaller --batch-size or --crop-len, or --device cpu.\n",
			             static_cast<unsigned long long>((c.devUsed + req.size) >> 20), static_cast<unsigned long long>(heap >> 20));
			std::exit(2);
		}
		c.devUsed += req.size;
		out.devBytes = req.size;
	}
	VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
	ai.allocationSize = req.size;
	ai.memoryTypeIndex = type;
	VK(vkAllocateMemory(c.dev, &ai, nullptr, &out.m));
	VK(vkBindBufferMemory(c.dev, out.b, out.m, 0));
	return out;
}

// host-visible buffer that the host reads back: cached memory when the device has it (reads are then not uncached
// PCIe reads); call invalidate() after the GPU has written it and before reading it
inline Buf makeBufReadback(const Ctx& c, size_t bytes, VkBufferUsageFlags usage) {
	Buf out;
	VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
	bi.size = bytes;
	bi.usage = usage;
	bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	VK(vkCreateBuffer(c.dev, &bi, nullptr, &out.b));
	VkMemoryRequirements req;
	vkGetBufferMemoryRequirements(c.dev, out.b, &req);
	uint32_t type = findMemFlags(c, req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
	if (type == UINT32_MAX)
		type = findMemFlags(c, req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
	if (type == UINT32_MAX) {
		std::fprintf(stderr, "no host-visible memory type\n");
		std::exit(2);
	}
	VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
	ai.allocationSize = req.size;
	ai.memoryTypeIndex = type;
	VK(vkAllocateMemory(c.dev, &ai, nullptr, &out.m));
	VK(vkBindBufferMemory(c.dev, out.b, out.m, 0));
	return out;
}

// makes device writes visible to the host for a mapped buffer (no-op for coherent memory)
inline void invalidate(const Ctx& c, const Buf& b, size_t bytes) {
	VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
	r.memory = b.m;
	r.offset = 0;
	r.size = VK_WHOLE_SIZE;
	(void)bytes;
	VK(vkInvalidateMappedMemoryRanges(c.dev, 1, &r));
}

inline Buf makeBuf(const Ctx& c, size_t bytes) {
	Buf out;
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

inline void upload(const Ctx& c, const Buf& b, const float* src, size_t count) {
	void* p;
	VK(vkMapMemory(c.dev, b.m, 0, count * sizeof(float), 0, &p));
	std::memcpy(p, src, count * sizeof(float));
	vkUnmapMemory(c.dev, b.m);
}

inline void download(const Ctx& c, const Buf& b, float* dst, size_t count) {
	void* p;
	VK(vkMapMemory(c.dev, b.m, 0, count * sizeof(float), 0, &p));
	std::memcpy(dst, p, count * sizeof(float));
	vkUnmapMemory(c.dev, b.m);
}

inline void destroy(const Ctx& c, Buf& b) {
	vkDestroyBuffer(c.dev, b.b, nullptr);
	vkFreeMemory(c.dev, b.m, nullptr);
	c.devUsed -= b.devBytes;
}

// spec: when given, the values of specialization constants 0 .. nspec-1 (32-bit uints)
inline Pipe makePipe(const Ctx& c, const char* spvPath, uint32_t nbind, uint32_t pushBytes,
                     const uint32_t* spec = nullptr, uint32_t nspec = 1) {
	Pipe p;
	p.nbind = nbind;
	std::vector<VkDescriptorSetLayoutBinding> binds(nbind);
	for (uint32_t i = 0; i < nbind; i++) binds[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
	VkDescriptorSetLayoutCreateInfo dsli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
	dsli.bindingCount = nbind;
	dsli.pBindings = binds.data();
	VK(vkCreateDescriptorSetLayout(c.dev, &dsli, nullptr, &p.dsl));
	VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pushBytes};
	VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
	pli.setLayoutCount = 1;
	pli.pSetLayouts = &p.dsl;
	pli.pushConstantRangeCount = 1;
	pli.pPushConstantRanges = &pcr;
	VK(vkCreatePipelineLayout(c.dev, &pli, nullptr, &p.pl));
	std::vector<uint32_t> spv = loadSpv(spvPath);
	VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
	smi.codeSize = spv.size() * 4;
	smi.pCode = spv.data();
	VK(vkCreateShaderModule(c.dev, &smi, nullptr, &p.sm));
	VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
	cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
	cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
	cpci.stage.module = p.sm;
	cpci.stage.pName = "main";
	std::vector<VkSpecializationMapEntry> specEntries;
	for (uint32_t i = 0; i < nspec; i++) specEntries.push_back({i, i * 4u, 4u});
	const VkSpecializationInfo specInfo{nspec, specEntries.data(), nspec * 4u, spec};
	if (spec) cpci.stage.pSpecializationInfo = &specInfo;
	cpci.layout = p.pl;
	VK(vkCreateComputePipelines(c.dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &p.p));
	return p;
}

// Binds bufs[0..nbind) as storage buffers 0..nbind-1, pushes `push`, dispatches `groups` workgroups, and waits.
inline void dispatch(const Ctx& c, const Pipe& p, const std::vector<Buf*>& bufs, const void* push, uint32_t pushBytes,
                     uint32_t groups) {
	VkDescriptorSetAllocateInfo dsa{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
	dsa.descriptorPool = c.dpool;
	dsa.descriptorSetCount = 1;
	dsa.pSetLayouts = &p.dsl;
	VkDescriptorSet ds;
	VK(vkAllocateDescriptorSets(c.dev, &dsa, &ds));
	std::vector<VkDescriptorBufferInfo> infos(bufs.size());
	std::vector<VkWriteDescriptorSet> writes(bufs.size());
	for (size_t i = 0; i < bufs.size(); i++) {
		infos[i] = {bufs[i]->b, 0, VK_WHOLE_SIZE};
		writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
		writes[i].dstSet = ds;
		writes[i].dstBinding = static_cast<uint32_t>(i);
		writes[i].descriptorCount = 1;
		writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
		writes[i].pBufferInfo = &infos[i];
	}
	vkUpdateDescriptorSets(c.dev, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
	VkCommandBufferAllocateInfo cba{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
	cba.commandPool = c.pool;
	cba.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
	cba.commandBufferCount = 1;
	VkCommandBuffer cb;
	VK(vkAllocateCommandBuffers(c.dev, &cba, &cb));
	VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
	bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	VK(vkBeginCommandBuffer(cb, &bi));
	vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.p);
	vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pl, 0, 1, &ds, 0, nullptr);
	vkCmdPushConstants(cb, p.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, pushBytes, push);
	vkCmdDispatch(cb, groups, 1, 1);
	VK(vkEndCommandBuffer(cb));
	VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
	VkFence fence;
	VK(vkCreateFence(c.dev, &fi, nullptr, &fence));
	VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
	si.commandBufferCount = 1;
	si.pCommandBuffers = &cb;
	VK(vkQueueSubmit(c.queue, 1, &si, fence));
	VK(vkWaitForFences(c.dev, 1, &fence, VK_TRUE, UINT64_MAX));
	vkDestroyFence(c.dev, fence, nullptr);
	vkFreeCommandBuffers(c.dev, c.pool, 1, &cb);
	vkFreeDescriptorSets(c.dev, c.dpool, 1, &ds);
}

inline void destroyPipe(const Ctx& c, Pipe& p) {
	vkDestroyPipeline(c.dev, p.p, nullptr);
	vkDestroyShaderModule(c.dev, p.sm, nullptr);
	vkDestroyPipelineLayout(c.dev, p.pl, nullptr);
	vkDestroyDescriptorSetLayout(c.dev, p.dsl, nullptr);
}

inline void shutdown(Ctx& c) {
	vkDestroyDescriptorPool(c.dev, c.dpool, nullptr);
	vkDestroyCommandPool(c.dev, c.pool, nullptr);
	vkDestroyDevice(c.dev, nullptr);
	vkDestroyInstance(c.inst, nullptr);
}

} // namespace vku
