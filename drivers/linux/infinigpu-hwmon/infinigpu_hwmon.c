// SPDX-License-Identifier: GPL-2.0
/*
 * infinigpu_hwmon.c — Lightweight Linux kernel telemetry bridge for InfiniGPU guests.
 *
 * Exposes an `infinigpu` hwmon device (temperature) and sysfs attributes
 * (`/sys/class/infinigpu/gpu0/{vram_used_bytes,vram_total_bytes,gpu_busy_percent,temperature_mc}`)
 * updated periodically from userspace (`infinigpu-telemetryd`) using host telemetry.
 */
#include <linux/device.h>
#include <linux/hwmon.h>
#include <linux/init.h>
#include <linux/kernel.h>
#include <linux/module.h>
#include <linux/platform_device.h>
#include <linux/sysfs.h>

static struct platform_device *infinigpu_pdev;
static struct device *infinigpu_hwmon_dev;

static u64 vram_used_bytes;
static u64 vram_total_bytes;
static u32 gpu_busy_percent;
static long temperature_mc; /* millidegrees Celsius */

static umode_t infinigpu_hwmon_is_visible(const void *drvdata,
					  enum hwmon_sensor_types type,
					  u32 attr, int channel)
{
	if (type == hwmon_temp && attr == hwmon_temp_input && channel == 0)
		return 0444;
	return 0;
}

static int infinigpu_hwmon_read(struct device *dev,
				enum hwmon_sensor_types type,
				u32 attr, int channel, long *val)
{
	if (type == hwmon_temp && attr == hwmon_temp_input && channel == 0) {
		*val = READ_ONCE(temperature_mc);
		return 0;
	}
	return -EOPNOTSUPP;
}

static const struct hwmon_channel_info *const infinigpu_hwmon_info[] = {
	HWMON_CHANNEL_INFO(temp, HWMON_T_INPUT),
	NULL
};

static const struct hwmon_ops infinigpu_hwmon_ops = {
	.is_visible = infinigpu_hwmon_is_visible,
	.read = infinigpu_hwmon_read,
};

static const struct hwmon_chip_info infinigpu_chip_info = {
	.ops = &infinigpu_hwmon_ops,
	.info = infinigpu_hwmon_info,
};

static ssize_t vram_used_bytes_show(struct device *dev, struct device_attribute *attr, char *buf)
{
	return sysfs_emit(buf, "%llu\n", READ_ONCE(vram_used_bytes));
}
static ssize_t vram_used_bytes_store(struct device *dev, struct device_attribute *attr,
				     const char *buf, size_t count)
{
	u64 val;
	if (kstrtou64(buf, 10, &val))
		return -EINVAL;
	WRITE_ONCE(vram_used_bytes, val);
	return count;
}
static DEVICE_ATTR_RW(vram_used_bytes);

static ssize_t vram_total_bytes_show(struct device *dev, struct device_attribute *attr, char *buf)
{
	return sysfs_emit(buf, "%llu\n", READ_ONCE(vram_total_bytes));
}
static ssize_t vram_total_bytes_store(struct device *dev, struct device_attribute *attr,
				      const char *buf, size_t count)
{
	u64 val;
	if (kstrtou64(buf, 10, &val))
		return -EINVAL;
	WRITE_ONCE(vram_total_bytes, val);
	return count;
}
static DEVICE_ATTR_RW(vram_total_bytes);

static ssize_t gpu_busy_percent_show(struct device *dev, struct device_attribute *attr, char *buf)
{
	return sysfs_emit(buf, "%u\n", READ_ONCE(gpu_busy_percent));
}
static ssize_t gpu_busy_percent_store(struct device *dev, struct device_attribute *attr,
				      const char *buf, size_t count)
{
	u32 val;
	if (kstrtou32(buf, 10, &val) || val > 100)
		return -EINVAL;
	WRITE_ONCE(gpu_busy_percent, val);
	return count;
}
static DEVICE_ATTR_RW(gpu_busy_percent);

static ssize_t temperature_mc_show(struct device *dev, struct device_attribute *attr, char *buf)
{
	return sysfs_emit(buf, "%ld\n", READ_ONCE(temperature_mc));
}
static ssize_t temperature_mc_store(struct device *dev, struct device_attribute *attr,
				    const char *buf, size_t count)
{
	long val;
	if (kstrtol(buf, 10, &val))
		return -EINVAL;
	WRITE_ONCE(temperature_mc, val);
	return count;
}
static DEVICE_ATTR_RW(temperature_mc);

static struct attribute *infinigpu_attrs[] = {
	&dev_attr_vram_used_bytes.attr,
	&dev_attr_vram_total_bytes.attr,
	&dev_attr_gpu_busy_percent.attr,
	&dev_attr_temperature_mc.attr,
	NULL,
};
ATTRIBUTE_GROUPS(infinigpu);

static int __init infinigpu_hwmon_init(void)
{
	int ret;

	infinigpu_pdev = platform_device_register_simple("infinigpu", -1, NULL, 0);
	if (IS_ERR(infinigpu_pdev))
		return PTR_ERR(infinigpu_pdev);

	ret = sysfs_create_groups(&infinigpu_pdev->dev.kobj, infinigpu_groups);
	if (ret) {
		platform_device_unregister(infinigpu_pdev);
		return ret;
	}

	infinigpu_hwmon_dev = hwmon_device_register_with_info(
		&infinigpu_pdev->dev, "infinigpu", NULL, &infinigpu_chip_info, NULL);
	if (IS_ERR(infinigpu_hwmon_dev)) {
		ret = PTR_ERR(infinigpu_hwmon_dev);
		sysfs_remove_groups(&infinigpu_pdev->dev.kobj, infinigpu_groups);
		platform_device_unregister(infinigpu_pdev);
		return ret;
	}

	pr_info("infinigpu_hwmon: registered InfiniGPU telemetry hwmon device\n");
	return 0;
}

static void __exit infinigpu_hwmon_exit(void)
{
	hwmon_device_unregister(infinigpu_hwmon_dev);
	sysfs_remove_groups(&infinigpu_pdev->dev.kobj, infinigpu_groups);
	platform_device_unregister(infinigpu_pdev);
	pr_info("infinigpu_hwmon: unregistered\n");
}

module_init(infinigpu_hwmon_init);
module_exit(infinigpu_hwmon_exit);

MODULE_AUTHOR("Infinibay Engineering");
MODULE_DESCRIPTION("InfiniGPU Guest Hardware Telemetry Bridge (hwmon/sysfs)");
MODULE_LICENSE("GPL");
