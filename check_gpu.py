import sys
import platform

print("="*60)
print(" 🔍 KIỂM TRA TRẠNG THÁI GPU & PYTORCH CHO DMV ")
print("="*60)

print(f"🖥️  Hệ điều hành  : {platform.system()} {platform.release()} ({platform.machine()})")
print(f"🐍 Python version: {sys.version.split()[0]}")

try:
    import torch
    print(f"🔥 PyTorch version: {torch.__version__}")
except ImportError:
    print("❌ LỖI: Chưa cài đặt PyTorch! Hãy chạy: pip install torch torchvision torchaudio")
    sys.exit(1)

print("\n--- 📊 KIỂM TRA CUDA / GPU ---")
cuda_avail = torch.cuda.is_available()
print(f"⚡ CUDA Có sẵn (is_available): {'✅ CÓ (True)' if cuda_avail else '❌ KHÔNG (False)'}")

if not cuda_avail:
    print("\n❌ NGUYÊN NHÂN KHÔNG DÙNG ĐƯỢC GPU:")
    print("   1. Gói PyTorch hiện tại của bạn là phiên bản CHỈ HỖ TRỢ CPU (CPU-only).")
    print("   2. Hoặc máy tính không có card đồ họa NVIDIA / chưa cài NVIDIA Driver.")
    print("\n💡 CÁCH KHẮC PHỤC:")
    print("   Chạy lệnh sau trong terminal để cài lại PyTorch phiên bản hỗ trợ GPU (CUDA 12.1):")
    print("   👉 pip uninstall torch torchvision torchaudio -y")
    print("   👉 pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121")
    print("="*60)
    sys.exit(0)

# If CUDA is available
device_count = torch.cuda.device_count()
print(f"🎮 Số lượng GPU phát hiện  : {device_count}")
print(f"🛠️ Phiên bản CUDA (PyTorch): {torch.version.cuda}")
if hasattr(torch.backends, 'cudnn') and torch.backends.cudnn.is_available():
    print(f"🏎️ cuDNN version          : {torch.backends.cudnn.version()}")

for i in range(device_count):
    print(f"\n[GPU #{i}]: {torch.cuda.get_device_name(i)}")
    cc_major, cc_minor = torch.cuda.get_device_capability(i)
    print(f"   • Compute Capability : {cc_major}.{cc_minor}")
    
    total_mem_gb = torch.cuda.get_device_properties(i).total_memory / (1024**3)
    print(f"   • Tổng VRAM          : {total_mem_gb:.2f} GB")
    
    # Check DMV requirement
    if cc_major < 6:
        print(f"   ⚠️ CẢNH BÁO: Compute Capability ({cc_major}.{cc_minor}) < 6.0!")
        print("      Card này quá cũ nên hệ thống DMV tự động hạ về CPU để tránh sập lỗi!")
    else:
        print("   ✅ Đạt chuẩn yêu cầu của DMV (>= 6.0 - hỗ trợ Pascal như GTX 1050 Ti).")

print("\n--- 🧪 THỬ NGHIỆM TẠO TENSOR TRÊN GPU ---")
try:
    x = torch.zeros(1000, 1000, device="cuda")
    y = x + 1
    print("✅ Thành công! Tính toán trên GPU hoạt động hoàn hảo.")
    print("\n🎉 KẾT LUẬN: Bạn HOÀN TOÀN CÓ THỂ sử dụng GPU cho hệ thống DMV!")
except Exception as e:
    print(f"❌ Thất bại khi chạy thử trên GPU: {e}")
    print("💡 Hệ thống DMV sẽ tự động chuyển sang CPU để bảo đảm an toàn.")

print("="*60)
