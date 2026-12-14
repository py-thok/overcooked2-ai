using System;
using System.Collections;
using System.Reflection;
using System.Text;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace OC2StateBridge
{
    /// <summary>
    /// Cached reflection field/property accessors and scalar/name helpers.
    /// </summary>
    public static partial class StateExtractor
    {
        private static readonly System.Collections.Generic.Dictionary<Type, System.Collections.Generic.Dictionary<string, FieldInfo>> _fieldCache =
            new System.Collections.Generic.Dictionary<Type, System.Collections.Generic.Dictionary<string, FieldInfo>>();
        private static readonly System.Collections.Generic.Dictionary<Type, System.Collections.Generic.Dictionary<string, PropertyInfo>> _propCache =
            new System.Collections.Generic.Dictionary<Type, System.Collections.Generic.Dictionary<string, PropertyInfo>>();

        private static string CleanName(string n)
        {
            const string clone = "(Clone)";
            int i = n.IndexOf(clone, StringComparison.Ordinal);
            return i >= 0 ? n.Remove(i).TrimEnd() : n;
        }

        private static float ToFloat(object o)
        {
            if (o is float) return (float)o;
            if (o is double) return (float)(double)o;
            if (o is int) return (float)(int)o;
            return -1f;
        }

        internal static object GetField(object obj, string name)
        {
            if (obj == null) return null;
            Type t = obj.GetType();
            System.Collections.Generic.Dictionary<string, FieldInfo> map;
            if (!_fieldCache.TryGetValue(t, out map))
            {
                map = new System.Collections.Generic.Dictionary<string, FieldInfo>();
                _fieldCache[t] = map;
            }
            FieldInfo f;
            if (!map.TryGetValue(name, out f))
            {
                Type cur = t;
                while (cur != null)
                {
                    f = cur.GetField(name, BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic);
                    if (f != null) break;
                    cur = cur.BaseType;
                }
                map[name] = f;
            }
            return f != null ? f.GetValue(obj) : null;
        }

        private static object GetProp(object obj, string name)
        {
            if (obj == null) return null;
            Type t = obj.GetType();
            System.Collections.Generic.Dictionary<string, PropertyInfo> map;
            if (!_propCache.TryGetValue(t, out map))
            {
                map = new System.Collections.Generic.Dictionary<string, PropertyInfo>();
                _propCache[t] = map;
            }
            PropertyInfo p;
            if (!map.TryGetValue(name, out p))
            {
                Type cur = t;
                while (cur != null)
                {
                    p = cur.GetProperty(name, BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic);
                    if (p != null) break;
                    cur = cur.BaseType;
                }
                map[name] = p;
            }
            return p != null ? p.GetValue(obj, null) : null;
        }
    }
}
