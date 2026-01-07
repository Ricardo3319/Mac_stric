#!/usr/bin/env python
"""
查看最佳模型信息

用法:
    python show_best_model.py              # 显示所有配置的最佳模型
    python show_best_model.py --preset small  # 显示特定配置的最佳模型
"""
import json
import argparse
from pathlib import Path

def show_model_info(info: dict, title: str = "模型信息"):
    """显示单个模型的详细信息"""
    print(f"\n{'='*60}")
    print(f"📊 {title}")
    print(f"{'='*60}")
    print(f"\n🏆 训练信息:")
    print(f"   保存回合: Episode {info.get('episode', 'N/A')}")
    print(f"   配置预设: {info.get('preset', 'N/A')}")
    print(f"   保存时间: {info.get('timestamp', 'N/A')}")
    if info.get('model_path'):
        print(f"   模型路径: {info.get('model_path')}")
    
    print(f"\n📈 性能指标:")
    print(f"   P99 延迟:   {info.get('p99_latency', 0):.2f}μs")
    print(f"   P99.9 延迟: {info.get('p999_latency', 0):.2f}μs")
    print(f"   平均延迟:   {info.get('avg_latency', 0):.2f}μs")
    print(f"   违约率:     {info.get('violation_rate', 0):.2%}")
    
    print(f"\n⚙️ 训练配置:")
    print(f"   节点数: {info.get('num_nodes', 'N/A')}")
    print(f"   到达率: {info.get('arrival_rate', 'N/A')} req/s")
    print(f"   Pareto α: {info.get('pareto_alpha', 'N/A')}")
    print(f"   Deadline Factor: {info.get('deadline_factor', 'N/A')}")
    print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(description='查看最佳模型信息')
    parser.add_argument('--preset', type=str, help='指定配置预设名称')
    args = parser.parse_args()
    
    checkpoint_dir = Path("checkpoints")
    best_model_dir = checkpoint_dir / "best_model"
    
    if args.preset:
        # 查看特定配置的模型
        info_file = best_model_dir / f"{args.preset}_info.json"
        if info_file.exists():
            with open(info_file, 'r') as f:
                info = json.load(f)
            show_model_info(info, f"{args.preset} 配置的最佳模型")
        else:
            print(f"⚠️ 未找到 {args.preset} 配置的最佳模型")
            print(f"   请先运行训练: python main.py train --preset {args.preset}")
    else:
        # 显示所有配置的最佳模型
        if best_model_dir.exists():
            info_files = list(best_model_dir.glob("*_info.json"))
            if info_files:
                print("\n" + "="*70)
                print("📁 所有已保存的最佳模型")
                print("="*70)
                
                # 按 P99 延迟排序显示
                models = []
                for info_file in info_files:
                    with open(info_file, 'r') as f:
                        info = json.load(f)
                        models.append(info)
                
                # 按 P99 延迟排序
                models.sort(key=lambda x: x.get('p99_latency', float('inf')))
                
                print(f"\n{'配置':<15} {'P99延迟':<12} {'P99.9延迟':<12} {'违约率':<10} {'Episode':<10}")
                print("-"*70)
                for m in models:
                    print(f"{m.get('preset', 'N/A'):<15} "
                          f"{m.get('p99_latency', 0):>8.2f}μs   "
                          f"{m.get('p999_latency', 0):>8.2f}μs   "
                          f"{m.get('violation_rate', 0):>8.2%}   "
                          f"Ep {m.get('episode', 'N/A')}")
                
                # 显示最佳模型的详细信息
                if models:
                    show_model_info(models[0], f"🥇 最佳模型 ({models[0].get('preset', 'N/A')})")
            else:
                print("⚠️ best_model 目录中没有模型信息文件")
        else:
            # 兼容旧版本：检查通用的 best_model_info.json
            general_info = checkpoint_dir / "best_model_info.json"
            if general_info.exists():
                with open(general_info, 'r') as f:
                    info = json.load(f)
                show_model_info(info, "当前最佳模型")
            else:
                print("⚠️ 尚未保存任何最佳模型")
                print("   请先运行训练: python main.py train --preset small")
                
                # 检查是否有模型文件
                if (checkpoint_dir / "best_model.pt").exists():
                    print("\n📁 发现 best_model.pt 文件，但没有对应的 info 文件")
                    print("   这是旧版本训练保存的模型，建议重新训练")


if __name__ == '__main__':
    main()
